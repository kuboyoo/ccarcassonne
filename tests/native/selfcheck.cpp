// 乱択の対局で不変条件を確かめる（docs/DESIGN.md §6-6）。ASan/UBSan でも回す。
// 得点の記録つきの apply が通常の apply と同じ局面を作ること、符号化・棋譜の再生・貪欲法も回す。
// 木探索（docs/SEARCH.md §4）: 多スレッドの collect/apply を不変条件つきで反復し、1スレッドの結果とビット一致を確かめる。
// 終盤の読み切り（docs/SOLVER.md「検証」）: スレッド数・枝刈りの有無で結果がビット一致し、証明と厳密値が整合する。
// TSan（CCARCASSONNE_TSAN=ON）でも回す。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ccarcassonne/engine.h"
#include "ccarcassonne/greedy.h"
#include "ccarcassonne/observation.h"
#include "ccarcassonne/search.h"
#include "ccarcassonne/solver.h"
#include "fixed_evaluator.h"

using namespace ccarcassonne;

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed (game %d)\n", __FILE__, __LINE__, #cond, g_game); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

static int g_game = 0;
static int16_t grid[65536];  // セル -> タイル番号（-1 は空き）

static void check(const State& s, int discarded) {
  // 72枚の保存
  int rem = 0;
  for (int t = 0; t < NUM_TYPES; ++t) rem += s.remaining[t];
  CHECK(rem == s.n_remaining);
  CHECK(s.n_tiles + s.n_remaining + (s.phase == AWAIT_MOVE) + discarded == TOTAL_TILES);
  int placed[NUM_TYPES] = {};
  for (int t = 0; t < s.n_tiles; ++t) ++placed[s.tile_type[t]];
  for (int t = 0; t < NUM_TYPES; ++t)
    CHECK(placed[t] + s.remaining[t] + (s.phase == AWAIT_MOVE && s.cur_type == t) <= TYPE_COUNT[t]);

  // 盤
  for (int t = 0; t < s.n_tiles; ++t) grid[s.tile_cell[t]] = static_cast<int16_t>(t);

  // comp / next / size / open / meep の整合
  CHECK(s.n_tiles == 0 || s.tile_base[s.n_tiles - 1] + NUM_PIECES[s.tile_type[s.n_tiles - 1]][s.tile_rot[s.n_tiles - 1]] == s.n_nodes);
  int total = 0;
  for (int x = 0; x < s.n_nodes; ++x) {
    int r = s.comp[x];
    CHECK(r < s.n_nodes && s.comp[r] == r);
    CHECK(s.tile_base[s.node_tile[x]] <= x);
    if (r != x) continue;
    int n = 0, open = 0, kind = -1;
    int y = r;
    do {
      CHECK(s.comp[y] == r);
      int t = s.node_tile[y], ty = s.tile_type[t], ro = s.tile_rot[t], p = y - s.tile_base[t];
      int k = KIND[ty][ro][p];
      CHECK(kind < 0 || kind == k);
      kind = k;
      for (int side = 0; side < 4; ++side)
        if (SIDE_MASK[ty][ro][p] >> side & 1) open += grid[(s.tile_cell[t] + detail::DCELL[side]) & 0xFFFF] < 0;
      ++n;
      CHECK(n <= s.n_nodes);
      y = s.next[y];
    } while (y != r);
    CHECK(n == s.size[r]);
    CHECK(open == s.open[r]);
    total += n;
    int cnt[2] = {0, 0};
    for (int p = 0; p < 2; ++p)
      for (uint16_t m : s.meeple_node[p])
        if (m != NO_NODE && s.comp[m] == r) ++cnt[p];
    CHECK(cnt[0] == s.meep[r][0] && cnt[1] == s.meep[r][1]);
    if (s.phase != OVER && kind <= ROAD && s.open[r] == 0) CHECK(cnt[0] + cnt[1] == 0);  // 完成した地物は空
  }
  CHECK(total == s.n_nodes);

  // ミープルの保存
  for (int p = 0; p < 2; ++p) {
    int on = 0;
    for (uint16_t m : s.meeple_node[p]) on += m != NO_NODE;
    CHECK(s.supply[p] + on == MEEPLES);
    if (s.phase == OVER) CHECK(on == 0);
  }

  // frontier: タイルに辺で隣接する空きマスと一致し、要求と隣のタイル番号が正しい
  int expect = 0;
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) {
      uint16_t c = static_cast<uint16_t>(s.tile_cell[t] + detail::DCELL[side]);
      if (grid[c] >= 0) continue;
      grid[c] = -2;  // 数えた印
    }
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) {
      uint16_t c = static_cast<uint16_t>(s.tile_cell[t] + detail::DCELL[side]);
      if (grid[c] == -2) {
        ++expect;
        grid[c] = -3;
      }
    }
  CHECK(expect == s.n_frontier);
  for (int i = 0; i < s.n_frontier; ++i) {
    uint16_t c = s.f_cell[i];
    CHECK(grid[c] == -3);
    grid[c] = -4;  // 重複の検出
    uint8_t req = 0;
    for (int side = 0; side < 4; ++side) {
      int u = grid[(c + detail::DCELL[side]) & 0xFFFF];
      if (u < 0) u = NO_TILE;
      CHECK(s.f_nb[i][side] == u);
      if (u != NO_TILE) req |= ((EDGES[s.tile_type[u]][s.tile_rot[u]] >> (2 * ((side + 2) & 3))) & 3) << (2 * side);
    }
    CHECK(s.f_req[i] == req);
  }

  // 修道院
  int mons = 0;
  for (int t = 0; t < s.n_tiles; ++t) mons += MONASTERY_PIECE[s.tile_type[t]][s.tile_rot[t]] >= 0;
  CHECK(mons == s.n_mon);
  for (int i = 0; i < s.n_mon; ++i) {
    int cnt = 0;
    for (int t = 0; t < s.n_tiles; ++t) cnt += detail::adjacent8(s.tile_cell[t], s.tile_cell[s.mon_tile[i]]);
    CHECK(cnt == s.mon_cnt[i]);
  }

  // 合法手: すべて is_legal、重複なし
  if (s.phase == AWAIT_MOVE) {
    static uint32_t buf[MAX_MOVES];
    int n = gen_moves(s, buf);
    CHECK(n > 0);
    for (int i = 0; i < n; ++i) {
      CHECK(is_legal(s, buf[i]));
      CHECK(i == 0 || buf[i] != buf[i - 1]);
    }
  }

  // 盤を消す
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) grid[(s.tile_cell[t] + detail::DCELL[side]) & 0xFFFF] = -1;
  for (int t = 0; t < s.n_tiles; ++t) grid[s.tile_cell[t]] = -1;
}

// 符号化して、トークン数・合法手の数と添字の範囲を確かめる。
static void check_encode(const State& s, int sym, const AuxSource* aux) {
  constexpr int T = MAX_TILES + MAX_FRONTIER;
  static uint8_t tokens[T * TOKEN_FEATURES], globals[GLOBAL_FEATURES];
  static int8_t coords[T * 2], owner[T * PLACES], complete[T * 5], points[T * PLACES], filled[T];
  static int16_t features[T * PLACES], finals[2];
  int32_t n_tokens = 0, n_frontier = 0;
  std::memset(tokens, 0, sizeof tokens);
  std::memset(coords, 0, sizeof coords);
  std::memset(globals, 0, sizeof globals);
  for (auto& f : features) f = -1;
  std::memset(owner, -1, sizeof owner);
  std::memset(complete, -1, sizeof complete);
  std::memset(points, -1, sizeof points);
  std::memset(filled, -1, sizeof filled);
  EncodeRow row{tokens, coords, features, globals, &n_tokens, &n_frontier, owner, complete, points, filled, finals};
  static std::vector<int32_t> legal;
  legal.clear();
  CHECK(encode_state(s, sym, T, row, legal, aux) == nullptr);
  CHECK(n_tokens == s.n_frontier + s.n_tiles && n_frontier == s.n_frontier);
  static uint32_t buf[MAX_MOVES];
  CHECK(static_cast<int>(legal.size()) == gen_moves(s, buf));
  for (int32_t id : legal) CHECK(id >= 0 && id < n_frontier * POLICY_PER_TOKEN);
  for (int k = 0; k < n_tokens; ++k) CHECK(tokens[k * TOKEN_FEATURES] + tokens[k * TOKEN_FEATURES + 1] == 1);
}

// 貪欲法の1局を束にして、途中の局面を再生・符号化する。
static void check_replay(uint64_t seed, Rng& rng) {
  static GameRecord rec;
  const double epsilon[2] = {0.1, 0.0}, cost[2] = {0.0, 0.5};
  play_greedy_game(seed, epsilon, cost, rec);
  int32_t game_offsets[2] = {0, rec.n_moves}, discard_offsets[MAX_TILES + 1] = {0};
  for (int k = 0; k < rec.n_moves; ++k) discard_offsets[k + 1] = discard_offsets[k] + rec.n_discards[k];
  GameBundle b{rec.draws, rec.discards, discard_offsets, rec.moves, game_offsets, rec.score, 1};
  static State pos, fin;
  static ScoreLog log;
  int ply = static_cast<int>(rng.below(rec.n_moves - 1));
  int phase = rng.below(2) ? AWAIT_MOVE : AWAIT_DRAW;
  CHECK(replay_game(b, 0, ply, phase, pos, fin, log) == nullptr);
  CHECK(pos.phase == phase && fin.phase == OVER);
  AuxSource aux{&log, &fin};
  check_encode(pos, static_cast<int>(rng.below(NUM_SYMS)), &aux);
  rec.score[0] += 1;
  CHECK(replay_game(b, 0, ply, phase, pos, fin, log) != nullptr);  // 最終得点の食い違い
}

// 乱択で進めた AWAIT_MOVE の局面（序盤から最後の1手まで）。
static State random_root(Rng& rng) {
  State s;
  init(s);
  const int plies = static_cast<int>(rng.below(72));
  for (int k = 0;; ++k) {
    draw_random(s, rng);
    if (k == plies || s.n_remaining == 0) return s;
    apply(s, random_move(s, rng));
    if (s.phase == OVER) {
      init(s);
      k = -1;
    }
  }
}

static void same_root(const SearchSlot& a, const SearchSlot& b) {
  CHECK(a.done == b.done && a.raw_value == b.raw_value && a.root_priors == b.root_priors);
  CHECK(a.nodes.size() == b.nodes.size() && a.edges.size() == b.edges.size());
  CHECK(std::memcmp(a.nodes.data(), b.nodes.data(), a.nodes.size() * sizeof(Node)) == 0);
  CHECK(std::memcmp(a.edges.data(), b.edges.data(), a.edges.size() * sizeof(Edge)) == 0);
}

// rounds 回の collect/apply。終えた slot は乱択で新しい根にするか空けておく。
static void check_search(int rounds, Rng& rng) {
  SearchConfig cfg;
  cfg.slots = 7;
  cfg.threads = 3;
  cfg.leaf_batch = 1 + static_cast<int>(rng.below(24));
  cfg.sym_mode = static_cast<SymMode>(rng.below(3));
  cfg.root_expand_all = rng.below(2);
  cfg.vl_penalty = 0.5 * static_cast<double>(rng.below(3));  // 0・0.5・1
  cfg.draw_select = static_cast<DrawSelect>(rng.below(3));    // 研究枠
  cfg.exact_leaf = rng.below(2);
  SearchConfig one = cfg;
  one.threads = 1;
  SearchSession a(cfg), b(one);
  LeafBatch ba, bb;
  auto start = [&](int slot) {
    const State root = random_root(rng);
    const int sims = 1 + static_cast<int>(rng.below(120));
    const bool noise = rng.below(2);
    const uint64_t seed = rng.next();
    a.set_root(slot, root, sims, noise, seed);
    b.set_root(slot, root, sims, noise, seed);
  };
  for (int i = 0; i < cfg.slots; ++i)
    if (rng.below(4)) start(i);
  for (int r = 0; r < rounds; ++r) {
    const std::vector<int32_t> fa = ba.step(a), fb = bb.step(b);
    CHECK(fa == fb);
    CHECK(ba.legal_ids == bb.legal_ids && ba.tokens == bb.tokens && ba.slot_of == bb.slot_of);
    for (int i = 0; i < cfg.slots; ++i) {
      const std::string err = a.slot(i).check();
      if (!err.empty()) std::fprintf(stderr, "search: %s\n", err.c_str());
      CHECK(err.empty());
    }
    for (int32_t i : fa) {
      const SearchSlot& sa = a.slot(i);
      CHECK(!sa.searching && sa.done == sa.simulations);
      same_root(sa, b.slot(i));
      if (rng.below(3)) start(i);
    }
    if (a.all_done())
      for (int i = 0; i < cfg.slots; ++i) start(i);
  }
}

// 30手目の局面（貪欲法と乱択）。
static State midgame_root(uint64_t seed) {
  Rng rng(seed);
  State s;
  init(s);
  for (int k = 0; k < 30; ++k) {
    draw_random(s, rng);
    apply(s, greedy_move(s, rng, 0.3, 1.0));
  }
  draw_random(s, rng);
  return s;
}

// 辺 e の子の種類（作った順）。子の連結リストは作った順の逆。
static std::vector<int> child_types(const SearchSlot& t, int e) {
  std::vector<int> out;
  for (int c = t.edges[e].child; c >= 0; c = t.nodes[c].sibling) out.push_back(t.nodes[c].type);
  std::reverse(out.begin(), out.end());
  return out;
}

// 引きの共通乱数（docs/SEARCH.md §4）: 根の辺の間で「k 番目に作った子の種類」が一致する割合。
static double child_agreement() {
  SearchConfig cfg;
  cfg.slots = 4;
  cfg.threads = 1;
  cfg.root_expand_all = true;
  SearchSession session(cfg);
  for (int i = 0; i < cfg.slots; ++i) session.set_root(i, midgame_root(100 + i), 3000, false, 7 + i);
  LeafBatch batch;
  while (!session.all_done()) batch.step(session);
  long same = 0, pairs = 0;
  for (int i = 0; i < cfg.slots; ++i) {
    const SearchSlot& t = session.slot(i);
    std::vector<std::vector<int>> kids;
    for (int k = 0; k < t.nodes[0].n_edges; ++k) {
      std::vector<int> c = child_types(t, t.nodes[0].first_edge + k);
      if (c.size() >= 2) kids.push_back(c);
    }
    for (size_t a = 0; a < kids.size(); ++a)
      for (size_t b = a + 1; b < kids.size(); ++b)
        for (size_t k = 0; k < std::min(kids[a].size(), kids[b].size()); ++k, ++pairs) same += kids[a][k] == kids[b][k];
  }
  CHECK(pairs > 1000);
  return static_cast<double>(same) / pairs;
}

// 1つの辺の最初の子の種類の頻度が残り枚数の比に合う（多数の seed でカイ二乗）。
static void check_draw_distribution() {
  const State root = midgame_root(5);
  State after = root;
  uint32_t moves[MAX_MOVES];
  gen_moves(root, moves);
  apply(after, moves[0]);
  CHECK(after.phase == AWAIT_DRAW);
  uint8_t types[NUM_TYPES], weights[NUM_TYPES];
  const int k = chance_outcomes(after, types, weights);
  CHECK(k >= 5);
  double total = 0;
  for (int i = 0; i < k; ++i) total += weights[i];
  SearchConfig cfg;
  cfg.slots = 250;
  cfg.threads = 1;
  cfg.fpu_reduction = 10;  // 2回目の探索も最初の辺（gen_moves の先頭）を訪れて引く
  SearchSession session(cfg);
  LeafBatch batch;
  long count[NUM_TYPES] = {};
  const int rounds = 16;
  for (int r = 0; r < rounds; ++r) {
    for (int i = 0; i < cfg.slots; ++i) session.set_root(i, root, 2, false, 1000003ull * r + i);
    while (!session.all_done()) batch.step(session);
    for (int i = 0; i < cfg.slots; ++i) {
      const std::vector<int> c = child_types(session.slot(i), session.slot(i).nodes[0].first_edge);
      CHECK(c.size() == 1);
      ++count[c[0]];
    }
  }
  const double n = static_cast<double>(rounds) * cfg.slots;
  double chi2 = 0;
  for (int i = 0; i < k; ++i) {
    const double expect = n * weights[i] / total;
    chi2 += (count[types[i]] - expect) * (count[types[i]] - expect) / expect;
  }
  if (!(chi2 < (k - 1) + 6 * std::sqrt(2.0 * (k - 1)))) std::fprintf(stderr, "chi2=%.1f k=%d\n", chi2, k);
  CHECK(chi2 < (k - 1) + 6 * std::sqrt(2.0 * (k - 1)));
}

// 確率節点の値の式（docs/SEARCH.md §2 の 4・§4）: 木を根から局面を作り直しながらたどり、v0_e・v_D を決まった評価器で
// 求め直して、全部の辺と決定節点が式を満たすことを確かめる。
static double g_prob_err = 0;
static void check_prob_node(const SearchSlot& t, int id, const State& s) {
  const Node& d = t.nodes[id];
  if (!d.n) return;
  double sum = fixed_value(s);  // v_D + Σ_e N_e · q_e^D
  long visits = 1;
  for (int k = 0; k < d.n_edges; ++k) {
    const Edge& e = t.edges[d.first_edge + k];
    if (!e.n) continue;
    State after = s;
    apply(after, e.move);
    double q;  // 辺の値（置いた直後の手番から見た値）
    if (after.phase == OVER) {
      CHECK(e.flags & EDGE_TERMINAL);
      q = search_detail::terminal_value(after);
    } else {
      CHECK(std::fabs(unpack_v0(e.v0) - fixed_value(after)) <= 0.6f / V0_SCALE);
      uint8_t types[NUM_TYPES], weights[NUM_TYPES];
      const int m = chance_outcomes(after, types, weights);
      int total = 0;
      for (int i = 0; i < m; ++i) total += weights[i];
      double ps = 0, vs = 0;
      for (int c = e.child; c >= 0; c = t.nodes[c].sibling) {
        const Node& x = t.nodes[c];
        CHECK(x.total == total && x.weight == after.remaining[x.type]);
        if (!x.n) continue;
        State child = after;
        draw(child, x.type);
        check_prob_node(t, c, child);
        ps += static_cast<double>(x.weight) / total;
        vs += static_cast<double>(x.weight) / total * x.w / x.n;
      }
      q = vs + (1 - ps) * unpack_v0(e.v0);
    }
    g_prob_err = std::max(g_prob_err, std::fabs(e.w / e.n - q));
    sum -= e.n * q;
    visits += e.n;
  }
  CHECK(visits == d.n);
  g_prob_err = std::max(g_prob_err, std::fabs(d.w / d.n - sum / visits));
}

static void check_prob_backup() {
  Rng rng(11);
  for (int r = 0; r < 12; ++r) {
    SearchConfig cfg;
    cfg.slots = 4;
    cfg.threads = 1;
    cfg.leaf_batch = 1 + static_cast<int>(rng.below(16));
    cfg.root_expand_all = rng.below(2);
    SearchSession session(cfg);
    std::vector<State> roots;
    for (int i = 0; i < cfg.slots; ++i) {
      roots.push_back(r % 2 ? random_root(rng) : midgame_root(rng.next()));
      session.set_root(i, roots[i], 50 + static_cast<int>(rng.below(1500)), rng.below(2), rng.next());
    }
    LeafBatch batch;
    while (!session.all_done()) batch.step(session);
    for (int i = 0; i < cfg.slots; ++i) {
      CHECK(session.slot(i).check().empty());
      check_prob_node(session.slot(i), 0, roots[i]);
    }
  }
  std::printf("prob backup: max error %.2e\n", g_prob_err);
  CHECK(g_prob_err <= 1e-4);
}

static void check_common_draws() {
  const double agree = child_agreement();
  std::printf("common draws: child agreement %.3f\n", agree);
  CHECK(agree > 0.9);
  check_draw_distribution();
}

// 研究枠の引きの選び方（docs/SEARCH.md §2「研究枠」・§4）。fpu_reduction を大きくして根の最初の辺だけを訪れ、
// pw_c を大きくして上限を効かなくする。boost の種類を引いた子の部分木だけ、次に引く側から見て −0.9 にする評価器
// （boost < 0 は決まった評価器のまま）。
struct DrawRun {
  std::vector<int> types, weights;  // 最初の辺の chance_outcomes
  int total = 0;
  std::vector<long> visits;  // 種類ごとの子の訪問数
  long samples = 0;          // 辺の標本の数 M = N_e − 1
};

static DrawRun draw_run(DrawSelect mode, int boost, int sims) {
  const State root = midgame_root(5);
  SearchConfig cfg;
  cfg.threads = 1;
  cfg.leaf_batch = 1;
  cfg.fpu_reduction = 10;
  cfg.pw_c = 1000;
  cfg.sym_mode = SymMode::NONE;
  cfg.draw_select = mode;
  SearchSession session(cfg);
  session.set_root(0, root, sims, false, 1);
  LeafBatch batch;
  while (!session.all_done()) {
    batch.collect(session);
    batch.evaluate();
    for (int i = 0; i < batch.B && boost >= 0; ++i) {  // 1 slot なので葉 i は slot 0 の i 番目
      const State& x = session.slot(0).leaves[i].state;
      const int k = root.n_tiles + 1;  // 根の手の次に引いたタイル
      const bool drew = x.n_tiles > k ? x.tile_type[k] == boost : x.n_tiles == k && x.phase == AWAIT_MOVE && x.cur_type == boost;
      if (drew) batch.values[i] = x.player == root.player ? 0.9f : -0.9f;
    }
    session.apply(batch.priors.data(), batch.offsets.data(), batch.values.data());
  }
  const SearchSlot& t = session.slot(0);
  CHECK(t.check().empty());
  const Edge& e = t.edges[t.nodes[0].first_edge];
  State after = root;
  apply(after, e.move);
  uint8_t types[NUM_TYPES], weights[NUM_TYPES];
  const int k = chance_outcomes(after, types, weights);
  DrawRun r;
  r.visits.assign(NUM_TYPES, 0);
  for (int i = 0; i < k; ++i) {
    r.types.push_back(types[i]);
    r.weights.push_back(weights[i]);
    r.total += weights[i];
  }
  for (int c = e.child; c >= 0; c = t.nodes[c].sibling) r.visits[t.nodes[c].type] = t.nodes[c].n;
  r.samples = e.n - 1;
  CHECK(e.n == sims);  // 根の辺は最初の1本だけ
  return r;
}

static void check_draw_select() {
  // "prob": D'Hondt（Jefferson）の割り当て。max_c P_c/(1+N_c) ≤ min_{N_c≥1} P_c/N_c（最後に選んだ時の得点が残りのどれ以上）、
  // 下の割当 N_c ≥ ⌊M·P_c⌋、N·P_c からのずれは 1 前後。
  const DrawRun p = draw_run(DrawSelect::PROB, -1, 2000);
  CHECK(p.types.size() >= 5);
  double lo = 0, hi = 1e9, dev = 0;
  long sum = 0;
  int kids = 0;
  for (size_t i = 0; i < p.types.size(); ++i) kids += p.visits[p.types[i]] > 0;
  for (size_t i = 0; i < p.types.size(); ++i) {
    const double P = static_cast<double>(p.weights[i]) / p.total;
    const long n = p.visits[p.types[i]];
    sum += n;
    lo = std::max(lo, P / (1 + n));
    if (n) hi = std::min(hi, P / n);
    dev = std::max(dev, std::fabs(n - P * p.samples));
    CHECK(n >= std::floor(P * p.samples));
  }
  std::printf("draw_select prob: M=%ld k=%d max|N-M*P|=%.2f\n", p.samples, kids, dev);
  CHECK(sum == p.samples && kids == static_cast<int>(p.types.size()));
  CHECK(lo <= hi + 1e-12);
  CHECK(dev <= 1.5);
  // 決定的
  const DrawRun p2 = draw_run(DrawSelect::PROB, -1, 2000);
  CHECK(p2.visits == p.visits);
  // "impact": boost の種類（確率の最も小さい種類）の子が "prob" より多くもらう
  size_t rare = 0;
  for (size_t i = 1; i < p.types.size(); ++i)
    if (p.weights[i] < p.weights[rare]) rare = i;
  const int boost = p.types[rare];
  const DrawRun bp = draw_run(DrawSelect::PROB, boost, 2000), bi = draw_run(DrawSelect::IMPACT, boost, 2000);
  std::printf("draw_select impact: boosted type %d (P=%.3f) visits prob %ld impact %ld\n", boost,
              static_cast<double>(p.weights[rare]) / p.total, bp.visits[boost], bi.visits[boost]);
  CHECK(bi.visits[boost] > 2 * bp.visits[boost]);
}

static bool same_result(const SolveResult& a, const SolveResult& b) {
  return a.status == b.status && a.best_move == b.best_move &&
         std::memcmp(&a.win_prob, &b.win_prob, sizeof(double)) == 0 &&
         std::memcmp(&a.expected_score_diff, &b.expected_score_diff, sizeof(double)) == 0;
}

// 乱択と貪欲法で山札が r（0〜2）枚まで進めた局面を読み切る。
static void check_solver(Rng& rng) {
  const int r = static_cast<int>(rng.below(3));
  State s;
  init(s);
  for (;;) {
    draw_random(s, rng);
    if (s.n_remaining <= r) break;
    apply(s, rng.below(2) ? random_move(s, rng) : greedy_move(s, rng, 0.0, 2.5));
    if (s.phase == OVER) init(s);
  }
  SolveConfig cfg;
  cfg.score_diff = rng.below(2);
  const SolveResult ref = solve(s, cfg);
  CHECK(ref.status != SolveStatus::TIMEOUT && ref.status != SolveStatus::UNPROVEN);
  CHECK((ref.status == SolveStatus::PROVEN_WIN) == (ref.win_prob == 1.0));
  CHECK((ref.status == SolveStatus::PROVEN_LOSS) == (ref.win_prob == 0.0));
  for (int threads : {3, 1})
    for (bool prune : {true, false}) {
      SolveConfig c = cfg;
      c.threads = threads;
      c.prune = prune;
      CHECK(same_result(solve(s, c), ref));
    }
  SolveConfig proof = cfg;
  proof.exact = false;
  const SolveResult p = solve(s, proof);
  CHECK(p.status == (ref.status == SolveStatus::SOLVED ? SolveStatus::UNPROVEN : ref.status));
}

int main(int argc, char** argv) {
  int games = argc > 1 ? std::atoi(argv[1]) : 10000;
  for (auto& v : grid) v = -1;
  Rng rng(20261124);
  long moves = 0;
  check_common_draws();
  check_prob_backup();
  check_draw_select();
  for (g_game = 0; g_game < games; ++g_game) {
    State s, logged;
    init(s);
    logged = s;
    static ScoreLog log;
    std::memset(&log, 0, sizeof log);
    int discarded = 0;
    check(s, discarded);
    while (s.phase != OVER) {
      int before = s.n_remaining;
      draw_random(s, rng);
      discarded += before - 1 - s.n_remaining;
      check(s, discarded);
      if (g_game % 10 == 0) check_encode(s, static_cast<int>(moves % NUM_SYMS), nullptr);
      before = s.n_remaining;
      uint32_t m = random_move(s, rng);
      logged = s;
      apply(s, m);
      apply(logged, m, log);
      CHECK(std::memcmp(&s, &logged, sizeof s) == 0);
      discarded += before - s.n_remaining;
      ++moves;
      check(s, discarded);
      if (g_game % 10 == 0 && s.phase != OVER) check_encode(s, static_cast<int>(moves % NUM_SYMS), nullptr);
    }
    if (g_game % 50 == 0) check_replay(rng.next(), rng);
    if (g_game % 100 == 0) check_search(40, rng);
    if (g_game % 20 == 0) check_solver(rng);
    CHECK(s.n_tiles + discarded == TOTAL_TILES);
  }
  std::printf("selfcheck ok: %d games, %ld moves\n", games, moves);
  return 0;
}
