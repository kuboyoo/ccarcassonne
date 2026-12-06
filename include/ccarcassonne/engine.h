// カルカソンヌ（基本72枚・2人対戦）のコア。ヘッダだけ、ヒープ確保なし（docs/DESIGN.md §4・§5）。
#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "tiles_generated.h"

namespace ccarcassonne {

enum Phase : uint8_t { AWAIT_DRAW = 0, AWAIT_MOVE = 1, OVER = 2 };

// 今終局したら、の得点の内訳の項目（projected_breakdown。docs/DESIGN.md §5 の表）。
enum Breakdown { BD_CITY_TILES, BD_CITY_PENNANTS, BD_ROAD, BD_MONASTERY, BD_FIELD, BD_FARMERS_LT3, BREAKDOWN };

constexpr int MAX_TILES = TOTAL_TILES;            // 72
constexpr int MAX_NODES = TOTAL_PIECES;           // 243
constexpr int MAX_FRONTIER = 2 * MAX_TILES + 2;   // 146（n 枚に辺で隣接する空きマスは 2n+2 以下）
constexpr int MAX_MONASTERIES = MONASTERY_TILES;  // 6
constexpr int MEEPLES = 7;
constexpr int MAX_MOVES = MAX_FRONTIER * 4 * (1 + MAX_PIECES);  // 5256
constexpr uint8_t NO_TILE = 0xFF;
constexpr uint16_t NO_NODE = 0xFFFF;

struct State {
  // 進行
  uint8_t phase;
  uint8_t player;
  uint8_t cur_type;
  uint8_t n_tiles, n_remaining, n_frontier, n_mon;
  uint16_t n_nodes;
  int16_t score[2];
  uint8_t supply[2];
  uint8_t remaining[NUM_TYPES];
  // 置いたタイル（置いた順）
  uint8_t tile_type[MAX_TILES], tile_rot[MAX_TILES];
  uint16_t tile_cell[MAX_TILES], tile_base[MAX_TILES];
  // 断片ノード
  uint16_t comp[MAX_NODES];
  uint16_t next[MAX_NODES];
  uint8_t node_tile[MAX_NODES];
  // 代表ノードでだけ有効
  uint8_t size[MAX_NODES];
  uint8_t open[MAX_NODES];
  uint8_t meep[MAX_NODES][2];
  // frontier
  uint16_t f_cell[MAX_FRONTIER];
  uint8_t f_req[MAX_FRONTIER];
  uint8_t f_nb[MAX_FRONTIER][4];
  // 修道院
  uint8_t mon_tile[MAX_MONASTERIES], mon_cnt[MAX_MONASTERIES];
  // 盤上のミープル
  uint16_t meeple_node[2][MEEPLES];
};

static_assert(std::is_trivially_copyable<State>::value, "State must be trivially copyable");
static_assert(std::is_standard_layout<State>::value, "State must be standard layout");
static_assert(sizeof(State) <= 4096, "State must fit in 4 KiB");

// 得点の記録（棋譜の再生で補助の教師を作るときだけ。docs/OBSERVATION.md「補助の教師」）。
// 地物が得点されたとき、その地物の全ノードに書く。
struct ScoreLog {
  uint8_t owner[MAX_NODES];   // 点を取った側のビット（1: 先手、2: 後手）。0 は得点されていない
  uint8_t points[MAX_NODES];  // 255 で切る
};

// splitmix64
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 0) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return static_cast<uint32_t>((static_cast<unsigned __int128>(next()) * n) >> 64); }
};

// [0, 1) の一様な実数（上位53bit）。
inline double uniform01(Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

// ---- 手とセル ----------------------------------------------------------------

inline uint16_t make_cell(int x, int y) { return static_cast<uint16_t>(((y + 128) << 8) | (x + 128)); }
inline int cell_x(uint16_t c) { return (c & 0xFF) - 128; }
inline int cell_y(uint16_t c) { return (c >> 8) - 128; }
inline uint32_t pack_move(int x, int y, int rot, int slot) {
  return (static_cast<uint32_t>(make_cell(x, y)) << 6) | (rot << 4) | slot;
}
inline uint16_t move_cell(uint32_t m) { return static_cast<uint16_t>(m >> 6); }
inline int move_rot(uint32_t m) { return (m >> 4) & 3; }
inline int move_slot(uint32_t m) { return m & 15; }

namespace detail {

constexpr int DCELL[4] = {256, 1, -256, -1};  // N,E,S,W

inline int popcount(uint64_t v) { return __builtin_popcountll(v); }

inline bool adjacent8(uint16_t a, uint16_t b) {
  int dx = (a & 0xFF) - (b & 0xFF), dy = (a >> 8) - (b >> 8);
  return a != b && dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1;
}

inline int find_frontier(const State& s, uint16_t cell) {
  for (int i = 0; i < s.n_frontier; ++i)
    if (s.f_cell[i] == cell) return i;
  return -1;
}

inline bool occupied(const State& s, int node) {
  const uint8_t* m = s.meep[s.comp[node]];
  return (m[0] | m[1]) != 0;
}

// frontier のマス i の4辺の隣の地物（回転に依存しない）。
struct Around {
  unsigned occ_side, occ_half;  // 占有された隣の地物に接する辺（4bit）・半辺（8bit）
  unsigned shared;              // 空きの隣の草原のうち2つ以上の半辺に接するものの半辺（occ_half が 0 なら求めず 0）
};

// 半辺ごとの隣の草原の代表（隣の草原がなければ NO_NODE）。
inline void half_comps(const State& s, int i, uint16_t comp[8]) {
  for (int side = 0; side < 4; ++side) {
    int u = s.f_nb[i][side];
    for (int h = 0; h < 2; ++h) {
      int hp = u == NO_TILE ? -1 : HALF_PIECE[s.tile_type[u]][s.tile_rot[u]][((side + 2) & 3) * 2 + 1 - h];
      comp[side * 2 + h] = hp < 0 ? NO_NODE : s.comp[s.tile_base[u] + hp];
    }
  }
}

inline void occupancy(const State& s, int i, Around& a) {
  a.occ_side = a.occ_half = a.shared = 0;
  unsigned halves = 0;
  uint16_t comp[8];
  for (int side = 0; side < 4; ++side) {
    int u = s.f_nb[i][side];
    if (u == NO_TILE) continue;
    int ut = s.tile_type[u], ur = s.tile_rot[u], ub = s.tile_base[u], os = (side + 2) & 3;
    int sp = SIDE_PIECE[ut][ur][os];
    if (sp >= 0 && occupied(s, ub + sp)) a.occ_side |= 1u << side;
    for (int h = 0; h < 2; ++h) {
      int hp = HALF_PIECE[ut][ur][os * 2 + 1 - h];
      if (hp < 0) continue;
      const int b = side * 2 + h;
      comp[b] = s.comp[ub + hp];
      halves |= 1u << b;
      if (occupied(s, ub + hp)) a.occ_half |= 1u << b;
    }
  }
  if (!a.occ_half) return;
  const unsigned free_halves = halves & ~a.occ_half;
  for (unsigned x = free_halves; x; x &= x - 1)
    for (unsigned y = x & (x - 1); y; y &= y - 1)
      if (comp[__builtin_ctz(x)] == comp[__builtin_ctz(y)]) a.shared |= (x & -x) | (y & -y);
}

// 遅い道（docs/DESIGN.md「合法手生成」）: 直接の判定で置けない草原の断片 blocked と置ける草原の断片 open があるとき、
// 置いた後に半辺の隣の草原を共有して blocked とつながる（閉包まで）open の断片のビット。稀なので呼び出しの外に出す。
// shared は Around::shared。
[[gnu::noinline, gnu::cold]] inline unsigned linked_fields(const State& s, int i, int type, int rot, unsigned blocked,
                                                         unsigned open, unsigned shared) {
  uint16_t comp[8];
  half_comps(s, i, comp);
  unsigned bh = 0;  // 置けない断片の半辺
  for (unsigned b = blocked; b; b &= b - 1) bh |= HALF_MASK[type][rot][__builtin_ctz(b)];
  unsigned out = 0;
  for (bool grew = true; grew;) {
    grew = false;
    for (unsigned o = open & ~out; o; o &= o - 1) {
      const int p = __builtin_ctz(o);
      const unsigned hm = HALF_MASK[type][rot][p];
      bool linked = false;
      for (unsigned x = hm & shared; x && !linked; x &= x - 1)
        for (unsigned y = bh & shared; y && !linked; y &= y - 1)
          linked = comp[__builtin_ctz(x)] == comp[__builtin_ctz(y)];
      if (linked) {
        out |= 1u << p;
        bh |= hm;
        grew = true;
      }
    }
  }
  return out;
}

// type を回転 rot で frontier のマス i に置くとき、ミープルを置ける断片のビット（gen_moves と is_legal が共有する唯一の判定）。
// a はそのマスの occupancy で、rot は置ける回転であること（辺がかみ合うので、占有の辺・半辺にはこのタイルの同じ種類の
// 断片がある）。占有は置いた後のつながった範囲で見る（docs/RULES.md「占有の判定」）。
inline unsigned free_pieces(const State& s, int i, const Around& a, int type, int rot) {
  unsigned hit = 0, fields_hit = 0;
  for (unsigned b = a.occ_side; b; b &= b - 1) hit |= 1u << SIDE_PIECE[type][rot][__builtin_ctz(b)];
  for (unsigned b = a.occ_half; b; b &= b - 1) fields_hit |= 1u << HALF_PIECE[type][rot][__builtin_ctz(b)];
  unsigned ok = ((1u << NUM_PIECES[type][rot]) - 1) & ~(hit | fields_hit);
  const unsigned open = FIELD_PIECES[type][rot] & ok;  // 直接の判定で置ける草原の断片
  if (__builtin_expect(a.shared != 0, 0) && fields_hit && open)
    ok &= ~linked_fields(s, i, type, rot, fields_hit, open, a.shared);
  return ok;
}

inline int piece_of(const State& s, int node, int& type, int& rot) {
  int t = s.node_tile[node];
  type = s.tile_type[t];
  rot = s.tile_rot[t];
  return node - s.tile_base[t];
}

// 代表ノード a, b の地物を併合し、新しい代表を返す（小さい方を付け替える）。
inline int merge(State& s, int a, int b) {
  if (s.size[a] < s.size[b]) {
    int t = a;
    a = b;
    b = t;
  }
  int x = b;
  do {
    s.comp[x] = static_cast<uint16_t>(a);
    x = s.next[x];
  } while (x != b);
  uint16_t t = s.next[a];
  s.next[a] = s.next[b];
  s.next[b] = t;
  s.size[a] += s.size[b];
  s.open[a] += s.open[b];
  s.meep[a][0] += s.meep[b][0];
  s.meep[a][1] += s.meep[b][1];
  return a;
}

inline void place_tile(State& s, uint16_t cell, int type, int rot) {
  int fi = find_frontier(s, cell);
  uint8_t nb[4];
  std::memcpy(nb, s.f_nb[fi], 4);
  int last = --s.n_frontier;
  if (fi != last) {
    s.f_cell[fi] = s.f_cell[last];
    s.f_req[fi] = s.f_req[last];
    std::memcpy(s.f_nb[fi], s.f_nb[last], 4);
  }

  int t = s.n_tiles++;
  int base = s.n_nodes;
  s.tile_type[t] = static_cast<uint8_t>(type);
  s.tile_rot[t] = static_cast<uint8_t>(rot);
  s.tile_cell[t] = cell;
  s.tile_base[t] = static_cast<uint16_t>(base);
  int np = NUM_PIECES[type][rot];
  for (int p = 0; p < np; ++p) {
    int n = base + p;
    s.comp[n] = s.next[n] = static_cast<uint16_t>(n);
    s.node_tile[n] = static_cast<uint8_t>(t);
    s.size[n] = 1;
    s.open[n] = static_cast<uint8_t>(popcount(SIDE_MASK[type][rot][p]));
    s.meep[n][0] = s.meep[n][1] = 0;
  }
  s.n_nodes = static_cast<uint16_t>(base + np);

  uint8_t edges = EDGES[type][rot];
  for (int side = 0; side < 4; ++side) {
    int os = (side + 2) & 3;
    int u = nb[side];
    if (u != NO_TILE) {
      int ut = s.tile_type[u], ur = s.tile_rot[u], ub = s.tile_base[u];
      int sp = SIDE_PIECE[type][rot][side];
      if (sp >= 0) {
        int ra = s.comp[base + sp], rb = s.comp[ub + SIDE_PIECE[ut][ur][os]];
        if (ra != rb) ra = merge(s, ra, rb);
        s.open[ra] -= 2;
      }
      for (int h = 0; h < 2; ++h) {
        int hp = HALF_PIECE[type][rot][side * 2 + h];
        if (hp < 0) continue;
        int ra = s.comp[base + hp], rb = s.comp[ub + HALF_PIECE[ut][ur][os * 2 + 1 - h]];
        if (ra != rb) merge(s, ra, rb);
      }
    } else {
      uint16_t nc = static_cast<uint16_t>(cell + DCELL[side]);
      int j = find_frontier(s, nc);
      if (j < 0) {
        j = s.n_frontier++;
        s.f_cell[j] = nc;
        s.f_req[j] = 0;
        std::memset(s.f_nb[j], NO_TILE, 4);
      }
      s.f_req[j] |= static_cast<uint8_t>(((edges >> (2 * side)) & 3) << (2 * os));
      s.f_nb[j][os] = static_cast<uint8_t>(t);
    }
  }

  for (int i = 0; i < s.n_mon; ++i)
    if (adjacent8(s.tile_cell[s.mon_tile[i]], cell)) ++s.mon_cnt[i];
  if (MONASTERY_PIECE[type][rot] >= 0) {
    uint8_t cnt = 0;
    for (int j = 0; j < t; ++j) cnt += adjacent8(s.tile_cell[j], cell);
    s.mon_tile[s.n_mon] = static_cast<uint8_t>(t);
    s.mon_cnt[s.n_mon] = cnt;
    ++s.n_mon;
  }
}

// 都市・道のタイル数（相異なるタイル）と盾の数。
inline void count_tiles(const State& s, int r, int& tiles, int& pennants) {
  uint64_t seen[2] = {0, 0};
  pennants = 0;
  int x = r;
  do {
    int type, rot, p = piece_of(s, x, type, rot);
    int t = s.node_tile[x];
    seen[t >> 6] |= 1ull << (t & 63);
    pennants += PENNANT[type][rot][p];
    x = s.next[x];
  } while (x != r);
  tiles = popcount(seen[0]) + popcount(seen[1]);
}

// 草原が接する完成した都市の数（同じ都市は1回）。
inline int completed_cities(const State& s, int r) {
  uint64_t seen[4] = {0, 0, 0, 0};
  int x = r;
  do {
    int type, rot, p = piece_of(s, x, type, rot);
    int base = s.tile_base[s.node_tile[x]];
    for (unsigned adj = CITY_ADJ[type][rot][p]; adj; adj &= adj - 1) {
      int c = s.comp[base + __builtin_ctz(adj)];
      if (s.open[c] == 0) seen[c >> 6] |= 1ull << (c & 63);
    }
    x = s.next[x];
  } while (x != r);
  return popcount(seen[0]) + popcount(seen[1]) + popcount(seen[2]) + popcount(seen[3]);
}

// 終局時（未完成として）の得点を、内訳の項目（Breakdown の [0]〜[4]）ごとに add(項目, 値) で渡す。
template <class Add>
inline void end_parts(const State& s, int r, Add add) {
  int type, rot, p = piece_of(s, r, type, rot);
  switch (KIND[type][rot][p]) {
    case CITY:
    case ROAD: {
      int tiles, pennants;
      count_tiles(s, r, tiles, pennants);
      if (KIND[type][rot][p] == CITY) {
        add(BD_CITY_TILES, tiles);
        add(BD_CITY_PENNANTS, pennants);
      } else {
        add(BD_ROAD, tiles);
      }
      return;
    }
    case FIELD:
      add(BD_FIELD, 3 * completed_cities(s, r));
      return;
    default:
      for (int i = 0; i < s.n_mon; ++i)
        if (s.mon_tile[i] == s.node_tile[r]) {
          add(BD_MONASTERY, 1 + s.mon_cnt[i]);
          return;
        }
  }
}

inline int end_points(const State& s, int r) {
  int pts = 0;
  end_parts(s, r, [&](int, int v) { pts += v; });
  return pts;
}

// 最多の側（同数なら両者）に加点し、ミープルを返す。
template <bool LOG>
inline void award(State& s, int r, int points, ScoreLog* log) {
  int m0 = s.meep[r][0], m1 = s.meep[r][1];
  if (m0 >= m1) s.score[0] += points;
  if (m1 >= m0) s.score[1] += points;
  if constexpr (LOG) {
    uint8_t owner = static_cast<uint8_t>((m0 >= m1) | (m1 >= m0) << 1);
    uint8_t pts = static_cast<uint8_t>(points < 255 ? points : 255);
    int x = r;
    do {
      log->owner[x] = owner;
      log->points[x] = pts;
      x = s.next[x];
    } while (x != r);
  }
  s.supply[0] += m0;
  s.supply[1] += m1;
  s.meep[r][0] = s.meep[r][1] = 0;
  for (auto& row : s.meeple_node)
    for (auto& n : row)
      if (n != NO_NODE && s.comp[n] == r) n = NO_NODE;
}

template <bool LOG>
inline void finish(State& s, ScoreLog* log) {
  std::memset(s.remaining, 0, sizeof s.remaining);
  s.n_remaining = 0;
  for (auto& row : s.meeple_node)
    for (uint16_t n : row)
      if (n != NO_NODE && occupied(s, n)) award<LOG>(s, s.comp[n], end_points(s, s.comp[n]), log);
  s.phase = OVER;
}

inline uint32_t remaining_mask(const State& s) {
  uint32_t m = 0;
  for (int t = 0; t < NUM_TYPES; ++t)
    if (s.remaining[t]) m |= 1u << t;
  return m;
}

}  // namespace detail

// ---- 進行 --------------------------------------------------------------------

// sym: 開始タイルを盤の対称で変換して置く（対称の検証用。docs/OBSERVATION.md「対称」）。
inline void init(State& s, int sym = 0) {
  std::memset(&s, 0, sizeof s);
  s.phase = AWAIT_DRAW;
  s.supply[0] = s.supply[1] = MEEPLES;
  for (int t = 0; t < NUM_TYPES; ++t) s.remaining[t] = TYPE_COUNT[t];
  const int type = SYM_TYPE[START_TYPE][sym];
  s.remaining[type] -= 1;
  s.n_remaining = TOTAL_TILES - 1;
  for (auto& row : s.meeple_node)
    for (auto& n : row) n = NO_NODE;
  uint16_t c = make_cell(0, 0);
  s.f_cell[0] = c;
  std::memset(s.f_nb[0], NO_TILE, 4);
  s.n_frontier = 1;
  detail::place_tile(s, c, type, SYM_ROT[START_TYPE][0][sym]);
}

// 残っていて、どこかに置ける種類のビット。
inline uint32_t placeable_mask(const State& s) {
  uint32_t m = 0;
  for (int i = 0; i < s.n_frontier; ++i) m |= FIT_TYPES[s.f_req[i]];
  return m & detail::remaining_mask(s);
}

inline void draw(State& s, int type) {
  --s.remaining[type];
  --s.n_remaining;
  s.cur_type = static_cast<uint8_t>(type);
  s.phase = AWAIT_MOVE;
}

inline void discard(State& s, int type) {
  --s.remaining[type];
  --s.n_remaining;
}

inline int draw_random(State& s, Rng& rng) {
  uint32_t mask = placeable_mask(s);
  for (;;) {
    uint32_t k = rng.below(s.n_remaining);
    int t = 0;
    while (k >= s.remaining[t]) k -= s.remaining[t++];
    if (mask >> t & 1) {
      draw(s, t);
      return t;
    }
    discard(s, t);
  }
}

inline int chance_outcomes(const State& s, uint8_t* types, uint8_t* weights) {
  uint32_t mask = placeable_mask(s);
  int n = 0;
  for (int t = 0; t < NUM_TYPES; ++t)
    if (mask >> t & 1) {
      types[n] = static_cast<uint8_t>(t);
      weights[n++] = s.remaining[t];
    }
  return n;
}

inline int gen_moves(const State& s, uint32_t* out) {
  if (s.phase != AWAIT_MOVE) return 0;
  const int type = s.cur_type;
  const bool can = s.supply[s.player] > 0;
  int n = 0;
  for (int i = 0; i < s.n_frontier; ++i) {
    unsigned rots = FIT[s.f_req[i]][type];
    if (!rots) continue;
    detail::Around around{0, 0, 0};
    if (can) detail::occupancy(s, i, around);
    uint32_t cm = static_cast<uint32_t>(s.f_cell[i]) << 6;
    for (; rots; rots &= rots - 1) {
      int rot = __builtin_ctz(rots);
      uint32_t m = cm | (rot << 4);
      out[n++] = m;
      if (!can) continue;
      for (unsigned ok = detail::free_pieces(s, i, around, type, rot); ok; ok &= ok - 1)
        out[n++] = m | SLOT[type][rot][__builtin_ctz(ok)];
    }
  }
  return n;
}

inline uint32_t random_move(const State& s, Rng& rng) {
  uint32_t buf[MAX_MOVES];
  int n = gen_moves(s, buf);
  return buf[rng.below(n)];
}

inline bool is_legal(const State& s, uint32_t m) {
  if (s.phase != AWAIT_MOVE || (m >> 22) != 0) return false;
  int rot = move_rot(m), slot = move_slot(m), type = s.cur_type;
  int i = detail::find_frontier(s, move_cell(m));
  if (i < 0 || slot >= NUM_SLOTS || !(FIT[s.f_req[i]][type] >> rot & 1)) return false;
  if (slot == 0) return true;
  int p = SLOT_PIECE[type][rot][slot];
  if (p < 0 || s.supply[s.player] == 0) return false;
  detail::Around around;
  detail::occupancy(s, i, around);
  return detail::free_pieces(s, i, around, type, rot) >> p & 1;
}

namespace detail {

template <bool LOG>
inline void apply_impl(State& s, uint32_t m, ScoreLog* log) {
  const int type = s.cur_type, rot = move_rot(m), slot = move_slot(m), pl = s.player;
  place_tile(s, move_cell(m), type, rot);
  const int base = s.tile_base[s.n_tiles - 1];
  if (slot) {
    int node = base + SLOT_PIECE[type][rot][slot];
    ++s.meep[s.comp[node]][pl];
    --s.supply[pl];
    for (auto& n : s.meeple_node[pl])
      if (n == NO_NODE) {
        n = static_cast<uint16_t>(node);
        break;
      }
  }
  for (int p = 0, np = NUM_PIECES[type][rot]; p < np; ++p) {
    if (KIND[type][rot][p] > ROAD) continue;
    int r = s.comp[base + p];
    if (s.open[r] == 0 && occupied(s, r)) {
      int tiles, pennants;
      count_tiles(s, r, tiles, pennants);
      award<LOG>(s, r, KIND[type][rot][p] == CITY ? 2 * (tiles + pennants) : tiles, log);
    }
  }
  for (int i = 0; i < s.n_mon; ++i) {
    if (s.mon_cnt[i] != 8) continue;
    int t = s.mon_tile[i];
    int node = s.tile_base[t] + MONASTERY_PIECE[s.tile_type[t]][s.tile_rot[t]];
    if (occupied(s, node)) award<LOG>(s, node, 9, log);
  }
  s.player ^= 1;
  s.phase = AWAIT_DRAW;
  if (s.n_remaining == 0 || placeable_mask(s) == 0) finish<LOG>(s, log);
}

}  // namespace detail

inline void apply(State& s, uint32_t m) { detail::apply_impl<false>(s, m, nullptr); }

// 得点の記録つき（棋譜の再生用）。
inline void apply(State& s, uint32_t m, ScoreLog& log) { detail::apply_impl<true>(s, m, &log); }

// ---- 勝敗（docs/RULES.md「勝敗」。勝者を決めるのはここだけ） ----------------------------

// 規則の版。1 = 同点は引き分け、2 = 同点は後手の勝ち。
constexpr int RULES_VERSION = 2;

// 最終得点差 margin（score[0] − score[1]）の勝者。得点の多い方、同点は後手（player 1）。
inline int winner_by_margin(int64_t margin) { return margin > 0 ? 0 : 1; }

// 終局の局面の勝者 0・1。
inline int winner(const State& s) { return winner_by_margin(s.score[0] - s.score[1]); }

namespace detail {

// 盤上のミープルがいる地物（終局の前は必ず未完成か草原）の代表を重複なく fn(r) へ渡す。
template <class F>
inline void for_each_occupied(const State& s, F fn) {
  uint16_t seen[2 * MEEPLES];
  int ns = 0;
  for (const auto& row : s.meeple_node)
    for (uint16_t n : row) {
      if (n == NO_NODE) continue;
      int r = s.comp[n];
      bool dup = false;
      for (int k = 0; k < ns; ++k) dup |= seen[k] == r;
      if (dup) continue;
      seen[ns++] = static_cast<uint16_t>(r);
      fn(r);
    }
}

}  // namespace detail

// 今終局したら、の得点の内訳（docs/DESIGN.md §5 の表）。終局後は全部 0。
inline void projected_breakdown(const State& s, int out[2][BREAKDOWN]) {
  std::memset(out, 0, sizeof(int) * 2 * BREAKDOWN);
  if (s.phase == OVER) return;
  detail::for_each_occupied(s, [&](int r) {
    const int m[2] = {s.meep[r][0], s.meep[r][1]};
    detail::end_parts(s, r, [&](int item, int v) {
      for (int p = 0; p < 2; ++p) {
        if (m[p] >= m[p ^ 1]) out[p][item] += v;
        if (item == BD_FIELD && v < 3 * 3) out[p][BD_FARMERS_LT3] += m[p];
      }
    });
  });
}

// 今終局したら、の得点（確定得点＋内訳 [0]〜[4] の和）。終局後は確定得点。
inline void projected_scores(const State& s, int out[2]) {
  out[0] = s.score[0];
  out[1] = s.score[1];
  if (s.phase == OVER) return;
  detail::for_each_occupied(s, [&](int r) {
    const int pts = detail::end_points(s, r);
    const int m0 = s.meep[r][0], m1 = s.meep[r][1];
    if (m0 >= m1) out[0] += pts;
    if (m1 >= m0) out[1] += pts;
  });
}

}  // namespace ccarcassonne
