// 観測 v1 の符号化・盤の対称・棋譜の束の再生（docs/OBSERVATION.md）。
// 1局面ずつの関数だけを持つ。束・スレッド・numpy は src/bindings.cpp。
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine.h"

namespace ccarcassonne {

constexpr int OBSERVATION_VERSION = 1;
constexpr int TOKEN_FEATURES = 88;
constexpr int GLOBAL_FEATURES = 60;
constexpr int PLACES = 13;  // 辺4・半辺8・修道院1
constexpr int POLICY_PER_TOKEN = 4 * NUM_SLOTS;  // 56

// ---- 盤の対称 ------------------------------------------------------------------

inline int sym_side(int d, int sym) {
  d = (d + (sym & 3)) & 3;
  return sym & 4 ? (4 - d) & 3 : d;
}

inline int sym_half(int h, int sym) { return sym_side(h >> 1, sym) * 2 + ((sym & 4) ? 1 - (h & 1) : (h & 1)); }

inline void sym_xy(int& x, int& y, int sym) {
  for (int k = 0; k < (sym & 3); ++k) {
    int t = x;
    x = y;
    y = -t;
  }
  if (sym & 4) x = -x;
}

inline int transform_type(int type, int sym) { return SYM_TYPE[type][sym]; }

// 種類 type のタイルを置く手 m を、盤の対称 sym で移す。m は合法な手（rot が正規、slot が有効）であること。
inline uint32_t transform_move(uint32_t m, int type, int sym) {
  int x = cell_x(move_cell(m)), y = cell_y(move_cell(m)), rot = move_rot(m);
  sym_xy(x, y, sym);
  return pack_move(x, y, SYM_ROT[type][rot][sym], SYM_SLOT[type][rot][sym][move_slot(m)]);
}

// ---- 特徴の名前と fingerprint ------------------------------------------------------

inline std::vector<std::string> token_feature_names() {
  std::vector<std::string> v = {"is_tile", "is_frontier"};
  const char* terrain[] = {"none", "city", "road", "field"};
  const char* edge[] = {"open", "tiles", "pennants", "my_meeples", "opp_meeples", "complete"};
  const char* half[] = {"my_meeples", "opp_meeples", "complete_cities", "open_cities"};
  for (int d = 0; d < 4; ++d)
    for (const char* k : terrain) v.push_back("edge" + std::to_string(d) + "_" + k);
  for (int d = 0; d < 4; ++d)
    for (const char* k : edge) v.push_back("edge" + std::to_string(d) + "_" + k);
  for (int h = 0; h < 8; ++h)
    for (const char* k : half) v.push_back("half" + std::to_string(h) + "_" + k);
  for (const char* k : {"mon_present", "mon_filled", "mon_my_meeple", "mon_opp_meeple", "pennant",
                        "my_meeple_on_tile", "opp_meeple_on_tile", "last_placed"})
    v.push_back(k);
  for (int r = 0; r < 4; ++r) v.push_back("fit_rot" + std::to_string(r));
  v.push_back("fit_tiles");
  v.push_back("fit_types");
  return v;
}

inline std::vector<std::string> global_feature_names() {
  std::vector<std::string> v = {"phase_draw", "phase_move"};
  for (int t = 0; t < NUM_TYPES; ++t) v.push_back("held" + std::to_string(t));
  for (int t = 0; t < NUM_TYPES; ++t) v.push_back("remaining" + std::to_string(t));
  for (const char* k : {"deck", "my_turns", "opp_turns", "my_score", "opp_score", "my_projected", "opp_projected",
                        "my_supply", "opp_supply", "first_player"})
    v.push_back(k);
  return v;
}

// 版・特徴の並び・補助の教師の形から計算する FNV-1a 64bit（16進16桁）。
inline std::string observation_fingerprint() {
  std::string text = "v" + std::to_string(OBSERVATION_VERSION) + "\ntokens";
  for (const auto& n : token_feature_names()) text += " " + n;
  text += "\nglobals";
  for (const auto& n : global_feature_names()) text += " " + n;
  text += "\nfeatures 13\naux_owner 13\naux_complete 5\naux_points 13\naux_filled 1\nfinal_scores 2\n";
  uint64_t h = 0xcbf29ce484222325ull;
  for (unsigned char c : text) h = (h ^ c) * 0x100000001b3ull;
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

// ---- 符号化 ----------------------------------------------------------------------

// 1局面の出力先（numpy の行）。aux_* は encode_positions のときだけ（それ以外は nullptr）。
struct EncodeRow {
  uint8_t* tokens;     // [T][88]
  int8_t* coords;      // [T][2]
  int16_t* features;   // [T][13]
  uint8_t* globals;    // [60]
  int32_t* n_tokens;
  int32_t* n_frontier;
  int8_t* aux_owner;     // [T][13]
  int8_t* aux_complete;  // [T][5]
  int8_t* aux_points;    // [T][13]
  int8_t* aux_filled;    // [T]
  int16_t* final_scores;  // [2]
};

// 補助の教師の材料: 得点の記録と終局の局面。
struct AuxSource {
  const ScoreLog* log;
  const State* final;
};

namespace detail {

inline uint8_t clip8(int v) { return static_cast<uint8_t>(v < 255 ? v : 255); }

inline int floor_half(int v) { return (v - (v & 1)) / 2; }

// 草原の地物 r が接する都市（同じ都市は1回）のうち、完成したものと未完成のもの。
inline void field_cities(const State& s, int r, int& done, int& open) {
  uint64_t seen[4] = {0, 0, 0, 0};
  done = open = 0;
  int x = r;
  do {
    int type, rot, p = piece_of(s, x, type, rot);
    int base = s.tile_base[s.node_tile[x]];
    for (unsigned adj = CITY_ADJ[type][rot][p]; adj; adj &= adj - 1) {
      int c = s.comp[base + __builtin_ctz(adj)];
      if (seen[c >> 6] >> (c & 63) & 1) continue;
      seen[c >> 6] |= 1ull << (c & 63);
      ++(s.open[c] == 0 ? done : open);
    }
    x = s.next[x];
  } while (x != r);
}

}  // namespace detail

// 局面 s を盤の対称 sym で符号化して row に書く。合法手の添字は legal へ追記する。
// 失敗（T が足りない・終局）なら理由を返し、成功なら nullptr。row は呼び出し側が詰め物で初期化しておく
// （tokens・coords は 0、features・aux は -1）。
inline const char* encode_state(const State& s, int sym, int T, const EncodeRow& row, std::vector<int32_t>& legal,
                                const AuxSource* aux = nullptr) {
  using namespace detail;
  if (s.phase == OVER) return "終局の局面は符号化しない";
  const int nf = s.n_frontier, nt = s.n_tiles, n = nf + nt;
  if (n > T) return "T がトークン数より小さい";
  const int me = s.player, opp = me ^ 1;

  int inv_side[4], inv_half[8];
  for (int d = 0; d < 4; ++d) inv_side[sym_side(d, sym)] = d;
  for (int h = 0; h < 8; ++h) inv_half[sym_half(h, sym)] = h;

  // 座標（sym をかけた後）と外接矩形の中心
  int8_t tx[MAX_TILES], ty[MAX_TILES], fx[MAX_FRONTIER], fy[MAX_FRONTIER];
  int minx = 1 << 20, maxx = -(1 << 20), miny = 1 << 20, maxy = -(1 << 20);
  for (int t = 0; t < nt; ++t) {
    int x = cell_x(s.tile_cell[t]), y = cell_y(s.tile_cell[t]);
    sym_xy(x, y, sym);
    tx[t] = static_cast<int8_t>(x);
    ty[t] = static_cast<int8_t>(y);
    minx = std::min(minx, x), maxx = std::max(maxx, x), miny = std::min(miny, y), maxy = std::max(maxy, y);
  }
  const int cx = floor_half(minx + maxx), cy = floor_half(miny + maxy);
  // frontier の並び: sym をかけた後のセルの昇順。order[k] = 元の frontier の番号、rank は逆
  uint8_t order[MAX_FRONTIER], rank[MAX_FRONTIER];
  uint16_t key[MAX_FRONTIER];
  for (int i = 0; i < nf; ++i) {
    int x = cell_x(s.f_cell[i]), y = cell_y(s.f_cell[i]);
    sym_xy(x, y, sym);
    fx[i] = static_cast<int8_t>(x);
    fy[i] = static_cast<int8_t>(y);
    key[i] = make_cell(x, y);
    order[i] = static_cast<uint8_t>(i);
  }
  std::sort(order, order + nf, [&](uint8_t a, uint8_t b) { return key[a] < key[b]; });
  for (int k = 0; k < nf; ++k) rank[order[k]] = static_cast<uint8_t>(k);

  // 地物ごとの集計（代表ノードで1回だけ数える）。都市・道は (タイル数, 盾の数)、草原は (完成都市, 未完成都市)
  uint8_t counted[MAX_NODES] = {};
  uint8_t agg[MAX_NODES][2];
  int16_t fid[MAX_NODES];
  std::fill(fid, fid + MAX_NODES, int16_t{-1});
  int16_t next_id = 0;
  auto stats = [&](int r) {
    if (counted[r]) return;
    counted[r] = 1;
    int type, rot, p = piece_of(s, r, type, rot);
    int a = 0, b = 0;
    if (KIND[type][rot][p] == FIELD)
      field_cities(s, r, a, b);
    else if (KIND[type][rot][p] <= ROAD)
      count_tiles(s, r, a, b);
    agg[r][0] = clip8(a);
    agg[r][1] = clip8(b);
  };

  // 盤上のミープルがいるタイル（ビット: 1 自分、2 相手）
  uint8_t on_tile[MAX_TILES] = {};
  for (int p = 0; p < 2; ++p)
    for (uint16_t node : s.meeple_node[p])
      if (node != NO_NODE) on_tile[s.node_tile[node]] |= static_cast<uint8_t>(p == me ? 1 : 2);

  const uint32_t rem_mask = remaining_mask(s);
  const int held = s.phase == AWAIT_MOVE ? SYM_TYPE[s.cur_type][sym] : -1;

  for (int k = 0; k < n; ++k) {
    const bool frontier = k < nf;
    const int fi = frontier ? order[k] : -1, t = frontier ? -1 : k - nf;
    uint8_t* v = row.tokens + static_cast<size_t>(k) * TOKEN_FEATURES;
    int16_t* fe = row.features + static_cast<size_t>(k) * PLACES;
    // 13個の欄の断片ノード（sym をかけた後の並び。なければ -1）と、辺の地形
    int node[PLACES];
    int terrain[4];
    std::fill(node, node + PLACES, -1);
    if (frontier) {
      v[1] = 1;
      for (int d2 = 0; d2 < 4; ++d2) {
        int d = inv_side[d2], u = s.f_nb[fi][d];
        terrain[d2] = (s.f_req[fi] >> (2 * d)) & 3;
        if (u == NO_TILE) continue;
        int ut = s.tile_type[u], ur = s.tile_rot[u], ub = s.tile_base[u], os = (d + 2) & 3;
        int sp = SIDE_PIECE[ut][ur][os];
        if (sp >= 0) node[d2] = ub + sp;
      }
      for (int h2 = 0; h2 < 8; ++h2) {
        int h = inv_half[h2], d = h >> 1, u = s.f_nb[fi][d];
        if (u == NO_TILE) continue;
        int ut = s.tile_type[u], ur = s.tile_rot[u], ub = s.tile_base[u], os = (d + 2) & 3;
        int hp = HALF_PIECE[ut][ur][os * 2 + 1 - (h & 1)];
        if (hp >= 0) node[4 + h2] = ub + hp;
      }
      row.coords[2 * k] = static_cast<int8_t>(fx[fi] - cx);
      row.coords[2 * k + 1] = static_cast<int8_t>(fy[fi] - cy);
      if (held >= 0) {
        int req2 = 0;
        for (int d = 0; d < 4; ++d) req2 |= ((s.f_req[fi] >> (2 * d)) & 3) << (2 * sym_side(d, sym));
        for (unsigned rots = FIT[req2][held]; rots; rots &= rots - 1) v[82 + __builtin_ctz(rots)] = 1;
      }
      uint32_t fit = FIT_TYPES[s.f_req[fi]] & rem_mask;
      int tiles = 0;
      for (uint32_t b = fit; b; b &= b - 1) tiles += s.remaining[__builtin_ctz(b)];
      v[86] = clip8(tiles);
      v[87] = static_cast<uint8_t>(popcount(fit));
    } else {
      v[0] = 1;
      const int type = s.tile_type[t], rot = s.tile_rot[t], base = s.tile_base[t];
      for (int d2 = 0; d2 < 4; ++d2) {
        int d = inv_side[d2];
        terrain[d2] = (EDGES[type][rot] >> (2 * d)) & 3;
        if (SIDE_PIECE[type][rot][d] >= 0) node[d2] = base + SIDE_PIECE[type][rot][d];
      }
      for (int h2 = 0; h2 < 8; ++h2) {
        int hp = HALF_PIECE[type][rot][inv_half[h2]];
        if (hp >= 0) node[4 + h2] = base + hp;
      }
      int mp = MONASTERY_PIECE[type][rot];
      if (mp >= 0) {
        node[12] = base + mp;
        v[74] = 1;
        for (int i = 0; i < s.n_mon; ++i)
          if (s.mon_tile[i] == t) v[75] = s.mon_cnt[i];
        v[76] = s.meep[base + mp][me];
        v[77] = s.meep[base + mp][opp];
      }
      for (int p = 0; p < NUM_PIECES[type][rot]; ++p) v[78] |= PENNANT[type][rot][p];
      v[79] = on_tile[t] & 1;
      v[80] = on_tile[t] >> 1;
      v[81] = t == nt - 1;
      row.coords[2 * k] = static_cast<int8_t>(tx[t] - cx);
      row.coords[2 * k + 1] = static_cast<int8_t>(ty[t] - cy);
    }
    for (int d2 = 0; d2 < 4; ++d2) {
      v[2 + 4 * d2 + terrain[d2]] = 1;
      if (node[d2] < 0) continue;
      int r = s.comp[node[d2]];
      stats(r);
      uint8_t* e = v + 18 + 6 * d2;
      e[0] = s.open[r];
      e[1] = agg[r][0];
      e[2] = agg[r][1];
      e[3] = s.meep[r][me];
      e[4] = s.meep[r][opp];
      e[5] = s.open[r] == 0;
    }
    for (int h2 = 0; h2 < 8; ++h2) {
      if (node[4 + h2] < 0) continue;
      int r = s.comp[node[4 + h2]];
      stats(r);
      uint8_t* e = v + 42 + 4 * h2;
      e[0] = s.meep[r][me];
      e[1] = s.meep[r][opp];
      e[2] = agg[r][0];
      e[3] = agg[r][1];
    }
    for (int j = 0; j < PLACES; ++j) {
      if (node[j] < 0) continue;
      int r = s.comp[node[j]];
      if (fid[r] < 0) fid[r] = next_id++;
      fe[j] = fid[r];
    }

    if (!aux) continue;
    const State& fin = *aux->final;
    if (frontier) {
      bool filled = false;
      for (int u = 0; u < fin.n_tiles; ++u) filled |= fin.tile_cell[u] == s.f_cell[fi];
      row.aux_filled[k] = filled;
      continue;
    }
    for (int j = 0; j < PLACES; ++j) {
      if (node[j] < 0) continue;
      int bits = aux->log->owner[node[j]];
      row.aux_owner[static_cast<size_t>(k) * PLACES + j] = static_cast<int8_t>((bits >> me & 1) | (bits >> opp & 1) << 1);
      int pts = aux->log->points[node[j]];
      row.aux_points[static_cast<size_t>(k) * PLACES + j] = static_cast<int8_t>(pts < 127 ? pts : 127);
      int8_t* c = row.aux_complete + static_cast<size_t>(k) * 5;
      if (j < 4) c[j] = fin.open[fin.comp[node[j]]] == 0;
      if (j == 12)
        for (int i = 0; i < fin.n_mon; ++i)
          if (fin.mon_tile[i] == t) c[4] = fin.mon_cnt[i] == 8;
    }
  }
  *row.n_tokens = n;
  *row.n_frontier = nf;

  uint8_t* g = row.globals;
  g[s.phase == AWAIT_DRAW ? 0 : 1] = 1;
  if (held >= 0) g[2 + held] = 1;
  for (int t = 0; t < NUM_TYPES; ++t) g[26 + SYM_TYPE[t][sym]] = s.remaining[t];
  g[50] = s.n_remaining;
  const int left = s.n_remaining + (s.phase == AWAIT_MOVE);
  g[51] = static_cast<uint8_t>((left + 1) / 2);
  g[52] = static_cast<uint8_t>(left / 2);
  int proj[2];
  projected_scores(s, proj);
  g[53] = clip8(s.score[me]);
  g[54] = clip8(s.score[opp]);
  g[55] = clip8(proj[me]);
  g[56] = clip8(proj[opp]);
  g[57] = s.supply[me];
  g[58] = s.supply[opp];
  g[59] = me == 0;
  if (aux) {
    row.final_scores[0] = aux->final->score[me];
    row.final_scores[1] = aux->final->score[opp];
  }

  uint32_t moves[MAX_MOVES];
  const int nm = gen_moves(s, moves);
  for (int i = 0; i < nm; ++i) {
    uint32_t m = transform_move(moves[i], s.cur_type, sym);
    int f = rank[find_frontier(s, move_cell(moves[i]))];
    legal.push_back(f * POLICY_PER_TOKEN + move_rot(m) * NUM_SLOTS + move_slot(m));
  }
  return nullptr;
}

// ---- 棋譜の束の再生 -------------------------------------------------------------

// 棋譜の束（docs/OBSERVATION.md「API」）。配列は呼び出し側が持つ。
struct GameBundle {
  const uint8_t* draws;
  const uint8_t* discards;
  const int32_t* discard_offsets;
  const uint32_t* moves;
  const int32_t* game_offsets;
  const int16_t* final_scores;  // [games][2]
  int n_games;
};

// 局 game を初めから終局まで、引き・捨て・手を検証しながら得点の記録つきで再生し、ply 手目の
// （phase が AWAIT_MOVE なら置く前、AWAIT_DRAW なら置いた直後の）局面を pos に写す。失敗なら理由を返す。
inline const char* replay_game(const GameBundle& b, int game, int ply, int phase, State& pos, State& fin,
                               ScoreLog& log) {
  const int lo = b.game_offsets[game], hi = b.game_offsets[game + 1];
  if (ply < 0 || ply >= hi - lo) return "ply が範囲外";
  if (phase != AWAIT_MOVE && phase != AWAIT_DRAW) return "phase は AWAIT_MOVE か AWAIT_DRAW";
  State& s = fin;
  init(s);
  std::memset(&log, 0, sizeof log);
  for (int k = lo; k < hi; ++k) {
    if (s.phase != AWAIT_DRAW) return "終局の後に手がある";
    const uint32_t placeable = placeable_mask(s);
    for (int i = b.discard_offsets[k]; i < b.discard_offsets[k + 1]; ++i) {
      int t = b.discards[i];
      if (t >= NUM_TYPES || s.remaining[t] == 0 || (placeable >> t & 1)) return "不正な捨て";
      discard(s, t);
    }
    int t = b.draws[k];
    if (t >= NUM_TYPES || !(placeable >> t & 1)) return "不正な引き";
    draw(s, t);
    if (!is_legal(s, b.moves[k])) return "不正な手";
    if (k - lo == ply && phase == AWAIT_MOVE) pos = s;
    apply(s, b.moves[k], log);
    if (k - lo == ply && phase == AWAIT_DRAW) {
      if (s.phase == OVER) return "最後の手の直後は終局の局面";
      pos = s;
    }
  }
  if (s.phase != OVER) return "棋譜が終局していない";
  if (s.score[0] != b.final_scores[2 * game] || s.score[1] != b.final_scores[2 * game + 1])
    return "再生した最終得点が棋譜の値と違う";
  return nullptr;
}

}  // namespace ccarcassonne
