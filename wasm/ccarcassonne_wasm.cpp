// WebAssembly の C の境界（docs/WASM.md）。src/bindings.cpp と同じ意味で、整数・実数・番地だけを受け渡す。1スレッド。
#include <emscripten/emscripten.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "ccarcassonne/engine.h"
#include "ccarcassonne/observation.h"
#include "ccarcassonne/search.h"
#include "ccarcassonne/solver.h"

using namespace ccarcassonne;

namespace {

const char* g_error = "";
int fail(const char* msg) {
  g_error = msg;
  return -1;
}

uint32_t g_out_u32[MAX_MOVES];
int32_t g_out_i32[MAX_TILES * 4];
int32_t g_info[34];
double g_solve[5];

// 網の入出力の束（docs/WASM.md「観測と網の入出力」）。
struct Batch {
  int n = 0, t = 0;
  std::vector<float> tokens, globals, policy, value, priors, values;
  std::vector<int32_t> coords, n_tokens, legal_ids, legal_offsets{0};
  std::vector<uint8_t> phase, sym;
  // encode_state の出力先（1行ずつ使い回す）
  std::vector<uint8_t> raw_tokens, raw_globals;
  std::vector<int8_t> raw_coords;
  std::vector<int16_t> raw_features;
  int32_t raw_n_tokens = 0, raw_n_frontier = 0;
  int32_t layout[14];

  void resize(int n_, int t_) {
    n = n_;
    t = t_;
    tokens.assign(size_t(n) * t * TOKEN_FEATURES, 0.0f);
    coords.assign(size_t(n) * t * 2, 0);
    n_tokens.assign(n, 0);
    globals.assign(size_t(n) * GLOBAL_FEATURES, 0.0f);
    legal_ids.clear();
    legal_offsets.assign(1, 0);
    phase.assign(n, 0);
    sym.assign(n, 0);
    policy.assign(size_t(n) * t * POLICY_PER_TOKEN, 0.0f);
    value.assign(n, 0.0f);
    raw_tokens.resize(size_t(t) * TOKEN_FEATURES);
    raw_coords.resize(size_t(t) * 2);
    raw_features.resize(size_t(t) * PLACES);
    raw_globals.resize(GLOBAL_FEATURES);
  }
  // 行 i の出力先（bindings.cpp の Outputs::row と同じ詰め物で初期化）。
  EncodeRow row() {
    std::fill(raw_tokens.begin(), raw_tokens.end(), 0);
    std::fill(raw_coords.begin(), raw_coords.end(), 0);
    std::fill(raw_features.begin(), raw_features.end(), int16_t{-1});
    std::fill(raw_globals.begin(), raw_globals.end(), 0);
    raw_n_tokens = raw_n_frontier = 0;
    return EncodeRow{raw_tokens.data(), raw_coords.data(), raw_features.data(), raw_globals.data(), &raw_n_tokens,
                     &raw_n_frontier, nullptr, nullptr, nullptr, nullptr, nullptr};
  }
  // row() に書いた行を網の入力の型へ写す。
  void store(int i) {
    std::copy(raw_tokens.begin(), raw_tokens.end(), tokens.begin() + size_t(i) * t * TOKEN_FEATURES);
    std::copy(raw_coords.begin(), raw_coords.end(), coords.begin() + size_t(i) * t * 2);
    std::copy(raw_globals.begin(), raw_globals.end(), globals.begin() + size_t(i) * GLOBAL_FEATURES);
    n_tokens[i] = raw_n_tokens;
  }
  void finish_legal() {
    priors.assign(legal_ids.size(), 0.0f);
    values.assign(n, 0.0f);
  }

  // 後処理: 合法手だけの softmax と 2·sigmoid − 1（学習側の legal_log_softmax と同じ式）。float64 で求めて float32 へ
  // 1回だけ丸める（float32 の exp・log は実装ごとに ulp が違い、環境で結果が変わるため。docs/WASM.md「後処理」）。
  void postprocess() {
    for (int i = 0; i < n; ++i) {
      const float* row = policy.data() + size_t(i) * t * POLICY_PER_TOKEN;
      const int lo = legal_offsets[i], hi = legal_offsets[i + 1];
      if (lo < hi) {
        double m = -INFINITY;
        for (int k = lo; k < hi; ++k) m = std::max(m, double{row[legal_ids[k]]});
        double z = 0;
        for (int k = lo; k < hi; ++k) z += std::exp(row[legal_ids[k]] - m);
        const double log_z = std::log(z);
        for (int k = lo; k < hi; ++k) priors[k] = static_cast<float>(std::exp((row[legal_ids[k]] - m) - log_z));
      }
      values[i] = static_cast<float>(2.0 / (1.0 + std::exp(-double{value[i]})) - 1.0);
    }
  }

  const int32_t* get_layout() {
    auto p = [](const void* q) { return static_cast<int32_t>(reinterpret_cast<uintptr_t>(q)); };
    const int32_t v[14] = {n, t, p(tokens.data()), p(coords.data()), p(n_tokens.data()), p(globals.data()),
                           p(legal_ids.data()), p(legal_offsets.data()), p(phase.data()), p(sym.data()),
                           p(policy.data()), p(value.data()), p(priors.data()), p(values.data())};
    std::memcpy(layout, v, sizeof v);
    return layout;
  }
};

struct Session {
  SearchSession s;
  Batch batch;
  bool awaiting_apply = false;
  std::vector<int64_t> offsets;
  std::vector<int32_t> finished;
  std::vector<uint32_t> root_moves;
  std::vector<int32_t> root_visits;
  std::vector<float> root_q, root_priors;
  int32_t root_layout[4];

  explicit Session(const SearchConfig& cfg) : s(cfg) {}

  // 根の辺（gen_moves の順）。根を評価する前は空。
  std::pair<const Edge*, int> root_edges(int slot) const {
    const SearchSlot& r = s.slot(slot);
    if (!r.root_evaluated()) return {nullptr, 0};
    return {r.edges.data() + r.nodes[0].first_edge, r.nodes[0].n_edges};
  }
};

bool type_ok(int type) { return type >= 0 && type < NUM_TYPES; }

}  // namespace

extern "C" {

// ---- 共通 ----
EMSCRIPTEN_KEEPALIVE const char* cc_last_error() { return g_error; }
EMSCRIPTEN_KEEPALIVE const char* cc_fingerprint() {
  static const std::string fp = observation_fingerprint();
  return fp.c_str();
}
EMSCRIPTEN_KEEPALIVE int cc_observation_version() { return OBSERVATION_VERSION; }
EMSCRIPTEN_KEEPALIVE int cc_rules_version() { return RULES_VERSION; }
EMSCRIPTEN_KEEPALIVE int cc_num_rot(int type) { return type_ok(type) ? NUM_ROT[type] : fail("種類の番号が範囲外"); }
EMSCRIPTEN_KEEPALIVE int cc_type_count(int type) { return type_ok(type) ? TYPE_COUNT[type] : fail("種類の番号が範囲外"); }
EMSCRIPTEN_KEEPALIVE int cc_slot_of_piece(int type, int rot, int piece) {
  if (!type_ok(type) || rot < 0 || rot >= NUM_ROT[type] || piece < 0 || piece >= NUM_PIECES[type][rot]) return -1;
  return SLOT[type][rot][piece];
}
EMSCRIPTEN_KEEPALIVE int cc_piece_of_slot(int type, int rot, int slot) {
  if (!type_ok(type) || rot < 0 || rot >= NUM_ROT[type] || slot < 0 || slot >= NUM_SLOTS) return -1;
  return SLOT_PIECE[type][rot][slot];
}
EMSCRIPTEN_KEEPALIVE uint32_t* cc_out_u32() { return g_out_u32; }
EMSCRIPTEN_KEEPALIVE int32_t* cc_out_i32() { return g_out_i32; }

// ---- 対局 ----
EMSCRIPTEN_KEEPALIVE State* cc_game_new(int sym) {
  if (sym < 0 || sym >= NUM_SYMS) return (fail("sym は 0〜7"), nullptr);
  State* s = new State;
  init(*s, sym);
  return s;
}
EMSCRIPTEN_KEEPALIVE State* cc_game_copy(const State* g) { return new State(*g); }
// Python の Game.snapshot() のバイト列（State そのもの。native と WASM で配置が同じ。docs/WASM.md「局面の受け渡し」）。
EMSCRIPTEN_KEEPALIVE int cc_state_size() { return sizeof(State); }
EMSCRIPTEN_KEEPALIVE State* cc_game_from_snapshot(const uint8_t* p, int len) {
  if (len != static_cast<int>(sizeof(State))) return (fail("スナップショットの長さが違う"), nullptr);
  State* s = new State;
  std::memcpy(s, p, sizeof(State));
  return s;
}
EMSCRIPTEN_KEEPALIVE void cc_game_free(State* g) { delete g; }

EMSCRIPTEN_KEEPALIVE int cc_game_draw(State* g, int type) {
  if (!type_ok(type)) return fail("種類の番号が範囲外");
  if (g->phase != AWAIT_DRAW) return fail("引く局面ではない");
  if (g->remaining[type] == 0) return fail("残っていない種類");
  if (placeable_mask(*g) >> type & 1) {
    draw(*g, type);
    return 1;
  }
  discard(*g, type);
  return 0;
}

EMSCRIPTEN_KEEPALIVE int cc_game_legal(const State* g) { return g->phase == AWAIT_MOVE ? gen_moves(*g, g_out_u32) : 0; }

EMSCRIPTEN_KEEPALIVE int cc_game_apply(State* g, uint32_t move) {
  if (!is_legal(*g, move)) return fail("不正な手");
  apply(*g, move);
  return 0;
}

// 検証なし（Python の apply_trusted）。先方の履歴の再生用（docs/WASM.md「先方の履歴の再生」）。
EMSCRIPTEN_KEEPALIVE void cc_game_apply_trusted(State* g, uint32_t move) { apply(*g, move); }

EMSCRIPTEN_KEEPALIVE const int32_t* cc_game_info(const State* g) {
  int proj[2];
  projected_scores(*g, proj);
  const int32_t head[10] = {g->phase,    g->player,    g->cur_type, g->score[0], g->score[1],
                            g->supply[0], g->supply[1], proj[0],     proj[1],     g->n_tiles};
  std::copy(head, head + 10, g_info);
  std::copy(g->remaining, g->remaining + NUM_TYPES, g_info + 10);
  return g_info;
}

EMSCRIPTEN_KEEPALIVE int cc_game_winner(const State* g) {
  if (g->phase != OVER) return fail("終局していない");
  return winner(*g);
}

EMSCRIPTEN_KEEPALIVE int cc_game_tiles(const State* g) {
  for (int t = 0; t < g->n_tiles; ++t) {
    int32_t* r = g_out_i32 + 4 * t;
    r[0] = cell_x(g->tile_cell[t]);
    r[1] = cell_y(g->tile_cell[t]);
    r[2] = g->tile_type[t];
    r[3] = g->tile_rot[t];
  }
  return g->n_tiles;
}

EMSCRIPTEN_KEEPALIVE int cc_game_meeples(const State* g) {
  int n = 0;
  for (int p = 0; p < 2; ++p)
    for (uint16_t node : g->meeple_node[p]) {
      if (node == NO_NODE) continue;
      const int t = g->node_tile[node], type = g->tile_type[t], rot = g->tile_rot[t];
      int32_t* r = g_out_i32 + 4 * n++;
      r[0] = p;
      r[1] = cell_x(g->tile_cell[t]);
      r[2] = cell_y(g->tile_cell[t]);
      r[3] = SLOT[type][rot][node - g->tile_base[t]];
    }
  return n;
}

// ---- 観測と網の入出力 ----
EMSCRIPTEN_KEEPALIVE Batch* cc_batch_new() { return new Batch; }
EMSCRIPTEN_KEEPALIVE void cc_batch_free(Batch* b) { delete b; }
EMSCRIPTEN_KEEPALIVE const int32_t* cc_batch_layout(Batch* b) { return b->get_layout(); }
EMSCRIPTEN_KEEPALIVE int cc_batch_postprocess(Batch* b) {
  b->postprocess();
  return 0;
}

EMSCRIPTEN_KEEPALIVE int cc_encode(Batch* b, const State* g, int sym, int multiple) {
  if (g->phase == OVER) return fail("終局の局面は符号化しない");
  if (sym < 0 || sym >= NUM_SYMS) return fail("sym は 0〜7");
  if (multiple < 1 || multiple > 4096) return fail("multiple は1〜4096");
  const int n = g->n_frontier + g->n_tiles;
  b->resize(1, (n + multiple - 1) / multiple * multiple);
  std::vector<int32_t> legal;
  if (const char* err = encode_state(*g, sym, b->t, b->row(), legal)) return fail(err);
  b->store(0);
  b->legal_ids = legal;
  b->legal_offsets = {0, static_cast<int32_t>(legal.size())};
  b->phase[0] = g->phase;
  b->sym[0] = static_cast<uint8_t>(sym);
  b->finish_legal();
  return b->t;
}

// ---- 探索 ----
EMSCRIPTEN_KEEPALIVE Session* cc_session_new(int slots, int leaf_batch, double c_puct, double fpu_reduction,
                                             double vl_penalty, double pw_c, double pw_alpha,
                                             double dirichlet_total_alpha, double dirichlet_epsilon, int sym_mode,
                                             int token_multiple, int root_expand_all) {
  if (sym_mode < 0 || sym_mode > 2) return (fail("sym_mode は 0〜2"), nullptr);
  const SearchConfig cfg{slots,      leaf_batch,           1,
                         c_puct,     fpu_reduction,        vl_penalty,
                         pw_c,       pw_alpha,             dirichlet_total_alpha,
                         dirichlet_epsilon, static_cast<SymMode>(sym_mode), token_multiple,
                         root_expand_all != 0};
  if (const char* err = cfg.invalid()) return (fail(err), nullptr);
  return new Session(cfg);
}
EMSCRIPTEN_KEEPALIVE void cc_session_free(Session* s) { delete s; }
EMSCRIPTEN_KEEPALIVE Batch* cc_session_batch(Session* s) { return &s->batch; }

EMSCRIPTEN_KEEPALIVE int cc_session_set_root(Session* s, int slot, const State* g, int simulations, int noise,
                                             uint32_t seed_lo, uint32_t seed_hi) {
  if (s->awaiting_apply) return fail("collect の後は apply を先に呼ぶ");
  if (slot < 0 || slot >= s->s.num_slots()) return fail("slot が範囲外");
  if (g->phase != AWAIT_MOVE) return fail("根は AWAIT_MOVE の局面");
  if (simulations < 1) return fail("simulations は1以上");
  s->s.set_root(slot, *g, simulations, noise != 0, (uint64_t{seed_hi} << 32) | seed_lo);
  return 0;
}

EMSCRIPTEN_KEEPALIVE int cc_session_all_done(const Session* s) { return s->s.all_done(); }

EMSCRIPTEN_KEEPALIVE int cc_session_collect(Session* s) {
  if (s->awaiting_apply) return fail("collect の後は apply を先に呼ぶ");
  const int B = s->s.collect();
  const int T = s->s.tokens_needed();
  Batch& b = s->batch;
  b.resize(B, T);
  s->offsets.resize(B + 1);
  s->s.legal_offsets(s->offsets.data());
  b.legal_offsets.assign(s->offsets.begin(), s->offsets.end());
  b.legal_ids.assign(s->offsets.back(), 0);
  std::vector<int32_t> slot_of(B);
  // 1スレッドなので row は葉の順に呼ばれる。前の葉を写してから次の葉の出力先を渡す。
  int cur = -1;
  s->s.encode(
      T,
      [&](int i) {
        if (cur >= 0) b.store(cur);
        cur = i;
        return b.row();
      },
      s->offsets.data(), b.legal_ids.data(), b.phase.data(), b.sym.data(), slot_of.data());
  if (cur >= 0) b.store(cur);
  b.finish_legal();
  s->awaiting_apply = true;
  return B;
}

EMSCRIPTEN_KEEPALIVE int cc_session_apply(Session* s) {
  if (!s->awaiting_apply) return fail("apply の前に collect を呼ぶ");
  Batch& b = s->batch;
  for (float p : b.priors)
    if (!(std::isfinite(p) && p >= 0)) return fail("priors は0以上の有限の値");
  for (float v : b.values)
    if (!(v >= -1 && v <= 1)) return fail("values は [-1, 1]");
  s->finished = s->s.apply(b.priors.data(), s->offsets.data(), b.values.data());
  s->awaiting_apply = false;
  return static_cast<int>(s->finished.size());
}

EMSCRIPTEN_KEEPALIVE int cc_session_apply_logits(Session* s) {
  if (!s->awaiting_apply) return fail("apply の前に collect を呼ぶ");
  s->batch.postprocess();
  return cc_session_apply(s);
}

EMSCRIPTEN_KEEPALIVE const int32_t* cc_session_finished(const Session* s) { return s->finished.data(); }

EMSCRIPTEN_KEEPALIVE int cc_session_root(Session* s, int slot) {
  if (slot < 0 || slot >= s->s.num_slots()) return fail("slot が範囲外");
  auto [e, n] = s->root_edges(slot);
  s->root_moves.resize(n);
  s->root_visits.resize(n);
  s->root_q.resize(n);
  for (int k = 0; k < n; ++k) {
    s->root_moves[k] = e[k].move;
    s->root_visits[k] = e[k].n;
    s->root_q[k] = e[k].n ? -e[k].w / e[k].n : 0.0f;
  }
  s->root_priors = s->s.slot(slot).root_priors;
  s->root_priors.resize(n);
  return n;
}

EMSCRIPTEN_KEEPALIVE const int32_t* cc_session_root_layout(Session* s) {
  auto p = [](const void* q) { return static_cast<int32_t>(reinterpret_cast<uintptr_t>(q)); };
  s->root_layout[0] = p(s->root_moves.data());
  s->root_layout[1] = p(s->root_visits.data());
  s->root_layout[2] = p(s->root_q.data());
  s->root_layout[3] = p(s->root_priors.data());
  return s->root_layout;
}

EMSCRIPTEN_KEEPALIVE float cc_session_root_value(const Session* s, int slot) {
  if (slot < 0 || slot >= s->s.num_slots()) return NAN;
  const SearchSlot& r = s->s.slot(slot);
  return r.root_evaluated() ? r.nodes[0].w / r.nodes[0].n : 0.0f;
}
EMSCRIPTEN_KEEPALIVE float cc_session_root_raw_value(const Session* s, int slot) {
  return slot < 0 || slot >= s->s.num_slots() ? NAN : s->s.slot(slot).raw_value;
}
EMSCRIPTEN_KEEPALIVE int cc_session_simulations(const Session* s, int slot) {
  return slot < 0 || slot >= s->s.num_slots() ? fail("slot が範囲外") : s->s.slot(slot).done;
}

EMSCRIPTEN_KEEPALIVE int cc_session_best_move(const Session* s, int slot) {
  if (slot < 0 || slot >= s->s.num_slots()) return fail("slot が範囲外");
  auto [e, n] = s->root_edges(slot);
  int best = -1;
  float best_q = 0;
  for (int k = 0; k < n; ++k) {
    const float q = e[k].n ? -e[k].w / e[k].n : 0.0f;
    if (best < 0 || e[k].n > e[best].n || (e[k].n == e[best].n && q > best_q)) {
      best = k;
      best_q = q;
    }
  }
  return best < 0 ? -1 : static_cast<int>(e[best].move);
}

// ---- 読み切り ----
EMSCRIPTEN_KEEPALIVE int cc_solve(const State* g, double max_ms, double max_nodes, int exact, int score_diff,
                                  const uint32_t* moves, int n_moves) {
  if (g->phase != AWAIT_MOVE) return fail("読み切りは AWAIT_MOVE の局面");
  if (g->n_remaining > SOLVE_MAX_DECK) return fail("読み切りは山札が10枚以下の局面");
  if (!(max_ms >= 0) || !(max_nodes >= 0)) return fail("max_ms・max_nodes は0以上");
  SolveConfig cfg;
  cfg.max_ms = static_cast<int64_t>(max_ms);
  cfg.max_nodes = static_cast<int64_t>(max_nodes);
  cfg.threads = 1;
  cfg.exact = exact != 0;
  cfg.score_diff = score_diff != 0;
  for (int i = 0; i < n_moves; ++i) {
    if (!is_legal(*g, moves[i])) return fail("moves に合法でない手がある");
    if (std::find(cfg.moves.begin(), cfg.moves.end(), moves[i]) != cfg.moves.end()) return fail("moves に同じ手がある");
    cfg.moves.push_back(moves[i]);
  }
  const SolveResult r = solve(*g, cfg);
  g_solve[0] = static_cast<double>(r.best_move);
  g_solve[1] = r.win_prob;
  g_solve[2] = r.expected_score_diff;
  g_solve[3] = static_cast<double>(r.nodes);
  g_solve[4] = r.elapsed_ms;
  return static_cast<int>(r.status);
}
EMSCRIPTEN_KEEPALIVE const double* cc_solve_result() { return g_solve; }

}  // extern "C"
