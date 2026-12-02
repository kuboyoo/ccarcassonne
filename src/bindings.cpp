// Python binding（docs/DESIGN.md §5 の「Python binding」、docs/OBSERVATION.md「API」）。一括・numpy・ID。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "ccarcassonne/engine.h"
#include "ccarcassonne/greedy.h"
#include "ccarcassonne/observation.h"
#include "ccarcassonne/search.h"
#include "ccarcassonne/solver.h"

namespace py = pybind11;
using namespace ccarcassonne;

namespace {

struct Game {
  State s;
  explicit Game(int sym = 0) {
    if (sym < 0 || sym >= NUM_SYMS) throw py::value_error("sym は 0〜7");
    init(s, sym);
  }

  void need(bool ok, const char* msg) const {
    if (!ok) throw py::value_error(msg);
  }
  void check_type(int type) const { need(type >= 0 && type < NUM_TYPES, "種類の番号が範囲外"); }
};

template <class T, size_t N>
py::tuple to_tuple(const T (&a)[N]) {
  py::tuple t(N);
  for (size_t i = 0; i < N; ++i) t[i] = static_cast<int>(a[i]);
  return t;
}

template <class T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

void need(bool ok, const char* msg) {
  if (!ok) throw py::value_error(msg);
}

int worker_count(int threads, int64_t items, int64_t per_worker) {
  int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  int w = threads > 0 ? threads : hw;
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(w, (items + per_worker - 1) / per_worker)));
}

// [0, n) を workers 個の連続した区間に分けて並列に回す。fn(lo, hi, worker)。
template <class F>
void parallel_chunks(int64_t n, int workers, F fn) {
  if (workers <= 1) {
    fn(int64_t{0}, n, 0);
    return;
  }
  std::vector<std::thread> pool;
  for (int w = 0; w < workers; ++w) pool.emplace_back(fn, n * w / workers, n * (w + 1) / workers, w);
  for (auto& th : pool) th.join();
}

// 符号化の出力（numpy の配列。aux_* は encode_positions のときだけ中身を持つ）。
struct Outputs {
  Arr<uint8_t> tokens;
  Arr<int8_t> coords;
  Arr<int16_t> features;
  Arr<int32_t> n_tokens, n_frontier;
  Arr<uint8_t> globals;
  Arr<int8_t> aux_owner, aux_complete, aux_points, aux_filled;
  Arr<int16_t> final_scores;
  bool with_aux;

  Outputs(py::ssize_t B, py::ssize_t T, bool aux)
      : tokens({B, T, py::ssize_t{TOKEN_FEATURES}}),
        coords({B, T, py::ssize_t{2}}),
        features({B, T, py::ssize_t{PLACES}}),
        n_tokens(B),
        n_frontier(B),
        globals({B, py::ssize_t{GLOBAL_FEATURES}}),
        aux_owner(std::vector<py::ssize_t>{aux ? B : 0, T, PLACES}),
        aux_complete(std::vector<py::ssize_t>{aux ? B : 0, T, 5}),
        aux_points(std::vector<py::ssize_t>{aux ? B : 0, T, PLACES}),
        aux_filled(std::vector<py::ssize_t>{aux ? B : 0, T}),
        final_scores(std::vector<py::ssize_t>{aux ? B : 0, 2}),
        with_aux(aux) {}

  // 行 i の出力先を詰め物で初期化して返す。
  EncodeRow row(py::ssize_t i, int T) {
    auto at = [&](auto& a, size_t per) { return a.mutable_data() + static_cast<size_t>(i) * per; };
    EncodeRow r{at(tokens, size_t(T) * TOKEN_FEATURES), at(coords, size_t(T) * 2), at(features, size_t(T) * PLACES),
                at(globals, GLOBAL_FEATURES), at(n_tokens, 1), at(n_frontier, 1), nullptr, nullptr, nullptr, nullptr,
                nullptr};
    std::memset(r.tokens, 0, size_t(T) * TOKEN_FEATURES);
    std::memset(r.coords, 0, size_t(T) * 2);
    std::fill(r.features, r.features + size_t(T) * PLACES, int16_t{-1});
    std::memset(r.globals, 0, GLOBAL_FEATURES);
    *r.n_tokens = *r.n_frontier = 0;
    if (with_aux) {
      r.aux_owner = at(aux_owner, size_t(T) * PLACES);
      r.aux_complete = at(aux_complete, size_t(T) * 5);
      r.aux_points = at(aux_points, size_t(T) * PLACES);
      r.aux_filled = at(aux_filled, size_t(T));
      r.final_scores = at(final_scores, 2);
      std::memset(r.aux_owner, -1, size_t(T) * PLACES);
      std::memset(r.aux_complete, -1, size_t(T) * 5);
      std::memset(r.aux_points, -1, size_t(T) * PLACES);
      std::memset(r.aux_filled, -1, size_t(T));
      r.final_scores[0] = r.final_scores[1] = 0;
    }
    return r;
  }
};

// 全行を GIL を解放して並列に符号化し、numpy の dict を返す。encode_row(i, row, legal) は失敗の理由か nullptr を返す。
// 合法手の添字はワーカーごとに連続した行の分を貯め、最後に行の順につなぐ。
template <class F>
py::dict encode_rows(py::ssize_t B, int T, int threads, bool aux, F encode_row) {
  need(T >= 1 && T <= 4096, "T は 1〜4096");
  Outputs out(B, T, aux);
  const int workers = worker_count(threads, B, 16);
  std::vector<std::vector<int32_t>> legal(workers);
  std::vector<int32_t> n_legal(B);
  std::vector<std::string> errors(workers);
  std::vector<py::ssize_t> error_row(workers, -1);
  {
    py::gil_scoped_release release;
    parallel_chunks(B, workers, [&](int64_t lo, int64_t hi, int w) {
      for (int64_t i = lo; i < hi; ++i) {
        size_t before = legal[w].size();
        const char* err = encode_row(i, out.row(i, T), legal[w]);
        if (err) {
          errors[w] = err;
          error_row[w] = i;
          return;
        }
        n_legal[i] = static_cast<int32_t>(legal[w].size() - before);
      }
    });
  }
  for (int w = 0; w < workers; ++w)
    if (error_row[w] >= 0) throw py::value_error("局面 " + std::to_string(error_row[w]) + ": " + errors[w]);
  size_t total = 0;
  for (auto& v : legal) total += v.size();
  Arr<int32_t> ids(static_cast<py::ssize_t>(total));
  Arr<int64_t> offsets(B + 1);
  int32_t* dst = ids.mutable_data();
  for (auto& v : legal) dst = std::copy(v.begin(), v.end(), dst);
  int64_t* off = offsets.mutable_data();
  off[0] = 0;
  for (py::ssize_t i = 0; i < B; ++i) off[i + 1] = off[i] + n_legal[i];

  py::dict d;
  d["tokens"] = out.tokens;
  d["coords"] = out.coords;
  d["features"] = out.features;
  d["n_tokens"] = out.n_tokens;
  d["n_frontier"] = out.n_frontier;
  d["globals"] = out.globals;
  d["legal_ids"] = ids;
  d["legal_offsets"] = offsets;
  if (aux) {
    d["aux_owner"] = out.aux_owner;
    d["aux_complete"] = out.aux_complete;
    d["aux_points"] = out.aux_points;
    d["aux_filled"] = out.aux_filled;
    d["final_scores"] = out.final_scores;
  }
  return d;
}

std::vector<uint8_t> check_syms(const Arr<int64_t>& syms, py::ssize_t B) {
  need(syms.ndim() == 1 && syms.shape(0) == B, "syms の長さが局面の数と違う");
  std::vector<uint8_t> out(B);
  for (py::ssize_t i = 0; i < B; ++i) {
    need(syms.data()[i] >= 0 && syms.data()[i] < NUM_SYMS, "sym は 0〜7");
    out[i] = static_cast<uint8_t>(syms.data()[i]);
  }
  return out;
}

py::dict encode(py::sequence states, const Arr<int64_t>& syms, int T, int threads) {
  const py::ssize_t B = static_cast<py::ssize_t>(py::len(states));
  std::vector<const State*> ptr(B);
  for (py::ssize_t i = 0; i < B; ++i) ptr[i] = &states[i].cast<const Game&>().s;
  const std::vector<uint8_t> sym = check_syms(syms, B);
  return encode_rows(B, T, threads, false, [&](int64_t i, const EncodeRow& row, std::vector<int32_t>& legal) {
    return encode_state(*ptr[i], sym[i], T, row, legal);
  });
}

// 棋譜の束（dict）の配列を持ち、形を確かめる。
struct Bundle {
  Arr<uint8_t> draws, discards;
  Arr<int32_t> discard_offsets, game_offsets;
  Arr<uint32_t> moves;
  Arr<int16_t> final_scores;
  GameBundle view;

  explicit Bundle(const py::dict& g)
      : draws(g["draws"]),
        discards(g["discards"]),
        discard_offsets(g["discard_offsets"]),
        game_offsets(g["game_offsets"]),
        moves(g["moves"]),
        final_scores(g["final_scores"]) {
    const py::ssize_t M = moves.size(), G = game_offsets.size() - 1;
    need(G >= 0 && draws.size() == M && discard_offsets.size() == M + 1, "棋譜の束の配列の長さが合わない");
    need(final_scores.size() == 2 * G, "final_scores は [局, 2]");
    const int32_t* go = game_offsets.data();
    const int32_t* d = discard_offsets.data();
    need(go[0] == 0 && go[G] == M, "game_offsets は 0 から手の数まで");
    for (py::ssize_t i = 0; i < G; ++i) need(go[i] <= go[i + 1], "game_offsets が減っている");
    need(d[0] == 0 && d[M] == discards.size(), "discard_offsets は 0 から捨ての数まで");
    for (py::ssize_t i = 0; i < M; ++i) need(d[i] <= d[i + 1], "discard_offsets が減っている");
    view = GameBundle{draws.data(), discards.data(), d, moves.data(), go, final_scores.data(), static_cast<int>(G)};
  }
};

py::dict encode_positions(const py::dict& games, const Arr<int64_t>& game_index, const Arr<int64_t>& ply,
                          const Arr<int64_t>& phase, const Arr<int64_t>& syms, int T, int threads) {
  const Bundle b(games);
  const py::ssize_t B = game_index.size();
  need(game_index.ndim() == 1 && ply.ndim() == 1 && phase.ndim() == 1, "game_index・ply・phase は1次元");
  need(ply.size() == B && phase.size() == B, "game_index・ply・phase の長さが違う");
  for (py::ssize_t i = 0; i < B; ++i) need(game_index.data()[i] >= 0 && game_index.data()[i] < b.view.n_games, "game_index が範囲外");
  const std::vector<uint8_t> sym = check_syms(syms, B);
  return encode_rows(B, T, threads, true, [&](int64_t i, const EncodeRow& row, std::vector<int32_t>& legal) {
    State pos, fin;
    ScoreLog log;
    const int64_t p = ply.data()[i];
    if (p < 0 || p > MAX_TILES) return "ply が範囲外";
    const char* err = replay_game(b.view, static_cast<int>(game_index.data()[i]), static_cast<int>(p),
                                  static_cast<int>(phase.data()[i]), pos, fin, log);
    if (err) return err;
    const AuxSource aux{&log, &fin};
    return encode_state(pos, sym[i], T, row, legal, &aux);
  });
}

// スカラーか席ごとの2要素（先手・後手）を受ける。
std::array<double, 2> per_seat(const py::object& v, const char* msg) {
  Arr<double> a(v);
  need(a.size() == 1 || a.size() == 2, msg);
  return {a.data()[0], a.data()[a.size() - 1]};
}

py::dict play_greedy_games(int n, uint64_t seed, const py::object& epsilon_arg, const py::object& cost_arg,
                           int threads) {
  need(n >= 0, "n は0以上");
  const auto epsilon = per_seat(epsilon_arg, "epsilon はスカラーか2要素");
  const auto cost = per_seat(cost_arg, "meeple_cost はスカラーか2要素");
  for (double e : epsilon) need(e >= 0 && e <= 1, "epsilon は 0〜1");
  for (double c : cost) need(std::isfinite(c), "meeple_cost は有限の実数");
  std::vector<uint64_t> seeds(n);
  Rng master(seed);
  for (auto& s : seeds) s = master.next();
  std::vector<GameRecord> recs(n);
  {
    py::gil_scoped_release release;
    parallel_chunks(n, worker_count(threads, n, 1), [&](int64_t lo, int64_t hi, int) {
      for (int64_t i = lo; i < hi; ++i) play_greedy_game(seeds[i], epsilon.data(), cost.data(), recs[i]);
    });
  }
  py::ssize_t M = 0, D = 0;
  for (const auto& r : recs) {
    M += r.n_moves;
    for (int k = 0; k < r.n_moves; ++k) D += r.n_discards[k];
  }
  Arr<uint8_t> draws(M), discards(D);
  Arr<int32_t> discard_offsets(M + 1), game_offsets(n + 1);
  Arr<uint32_t> moves(M);
  Arr<int16_t> final_scores({py::ssize_t{n}, py::ssize_t{2}});
  py::ssize_t m = 0, d = 0;
  game_offsets.mutable_data()[0] = 0;
  discard_offsets.mutable_data()[0] = 0;
  for (int i = 0; i < n; ++i) {
    const GameRecord& r = recs[i];
    int nd = 0;
    for (int k = 0; k < r.n_moves; ++k, ++m) {
      draws.mutable_data()[m] = r.draws[k];
      moves.mutable_data()[m] = r.moves[k];
      for (int c = 0; c < r.n_discards[k]; ++c) discards.mutable_data()[d++] = r.discards[nd++];
      discard_offsets.mutable_data()[m + 1] = static_cast<int32_t>(d);
    }
    game_offsets.mutable_data()[i + 1] = static_cast<int32_t>(m);
    final_scores.mutable_data()[2 * i] = r.score[0];
    final_scores.mutable_data()[2 * i + 1] = r.score[1];
  }
  py::dict out;
  out["draws"] = draws;
  out["discards"] = discards;
  out["discard_offsets"] = discard_offsets;
  out["moves"] = moves;
  out["game_offsets"] = game_offsets;
  out["final_scores"] = final_scores;
  return out;
}

// 終盤の読み切り（docs/SOLVER.md「API」）。
SolveConfig solve_config(const State& s, int64_t max_ms, int threads, int64_t max_nodes, bool exact, bool score_diff,
                         bool prune) {
  need(s.phase == AWAIT_MOVE, "読み切りは AWAIT_MOVE の局面");
  need(s.n_remaining <= SOLVE_MAX_DECK, "読み切りは山札が10枚以下の局面");
  need(max_ms >= 0 && max_nodes >= 0 && threads >= 0, "max_ms・max_nodes・threads は0以上");
  SolveConfig cfg;
  cfg.max_ms = max_ms;
  cfg.max_nodes = max_nodes;
  cfg.threads = threads;
  cfg.exact = exact;
  cfg.score_diff = score_diff;
  cfg.prune = prune;
  return cfg;
}

py::dict solve_py(const Game& g, int64_t max_ms, int threads, int64_t max_nodes, bool exact, bool score_diff,
                  bool prune, const py::object& moves) {
  SolveConfig cfg = solve_config(g.s, max_ms, threads, max_nodes, exact, score_diff, prune);
  if (!moves.is_none()) {
    for (auto m : moves) {
      const uint32_t mv = m.cast<uint32_t>();
      need(is_legal(g.s, mv), "moves に合法でない手がある");
      need(std::find(cfg.moves.begin(), cfg.moves.end(), mv) == cfg.moves.end(), "moves に同じ手がある");
      cfg.moves.push_back(mv);
    }
    need(!cfg.moves.empty(), "moves が空");
  }
  SolveResult r;
  {
    py::gil_scoped_release release;
    r = solve(g.s, cfg);
  }
  py::dict d;
  d["status"] = static_cast<int>(r.status);
  d["best_move"] = r.best_move < 0 ? py::object(py::none()) : py::object(py::int_(r.best_move));
  d["win_prob"] = r.win_prob;
  d["expected_score_diff"] = r.expected_score_diff;
  d["nodes"] = r.nodes;
  d["elapsed_ms"] = r.elapsed_ms;
  return d;
}

// best_move_by の重み（float64 [2, LINEAR_FEATURES]）。
struct LinearWeights {
  double w[2][LINEAR_FEATURES];
  explicit LinearWeights(const Arr<double>& a) {
    need(a.ndim() == 2 && a.shape(0) == 2 && a.shape(1) == LINEAR_FEATURES, "weights は [2, 8]");
    std::memcpy(w, a.data(), sizeof w);
  }
};

std::pair<uint32_t, double> best_move_by_py(const Game& g, const Arr<double>& weights) {
  need(g.s.phase == AWAIT_MOVE, "置く局面ではない");
  const LinearWeights lw(weights);
  py::gil_scoped_release release;
  double value;
  const uint32_t m = best_move_by(g.s, lw.w, value);
  return {m, value};
}

std::pair<Arr<uint32_t>, Arr<double>> best_move_by_batch(py::sequence games, const Arr<double>& weights, int threads) {
  const py::ssize_t B = static_cast<py::ssize_t>(py::len(games));
  const LinearWeights lw(weights);
  need(threads >= 0, "threads は0以上");
  std::vector<const State*> ptr(B);
  for (py::ssize_t i = 0; i < B; ++i) {
    ptr[i] = &games[i].cast<const Game&>().s;
    need(ptr[i]->phase == AWAIT_MOVE, "置く局面ではない");
  }
  Arr<uint32_t> moves(B);
  Arr<double> values(B);
  {
    py::gil_scoped_release release;
    uint32_t* mv = moves.mutable_data();
    double* val = values.mutable_data();
    parallel_chunks(B, worker_count(threads, B, 8), [&](int64_t lo, int64_t hi, int) {
      for (int64_t i = lo; i < hi; ++i) mv[i] = best_move_by(*ptr[i], lw.w, val[i]);
    });
  }
  return {moves, values};
}

Arr<int32_t> random_playouts(const Game& g, int n, uint64_t seed, int threads) {
  need(n >= 0, "n は0以上");
  need(threads >= 0, "threads は0以上");
  Arr<int32_t> out(n);
  {
    py::gil_scoped_release release;
    int32_t* o = out.mutable_data();
    parallel_chunks(n, worker_count(threads, n, 8), [&](int64_t lo, int64_t hi, int) {
      for (int64_t i = lo; i < hi; ++i) {
        Rng rng(seed + static_cast<uint64_t>(i));
        o[i] = random_playout(g.s, rng);
      }
    });
  }
  return out;
}

py::dict solve_batch(py::sequence games, int64_t max_ms, int threads, int64_t max_nodes, bool exact, bool score_diff) {
  const py::ssize_t B = static_cast<py::ssize_t>(py::len(games));
  std::vector<const State*> ptr(B);
  SolveConfig cfg;
  for (py::ssize_t i = 0; i < B; ++i) {
    ptr[i] = &games[i].cast<const Game&>().s;
    cfg = solve_config(*ptr[i], max_ms, 1, max_nodes, exact, score_diff, true);
  }
  need(threads >= 0, "threads は0以上");
  Arr<int8_t> status(B);
  Arr<int64_t> best(B), nodes(B);
  Arr<double> win(B), diff(B), ms(B);
  {
    py::gil_scoped_release release;
    std::atomic<int64_t> next{0};
    parallel_chunks(B, worker_count(threads, B, 1), [&](int64_t, int64_t, int) {
      for (int64_t i; (i = next.fetch_add(1)) < B;) {
        const SolveResult r = solve(*ptr[i], cfg);
        status.mutable_data()[i] = static_cast<int8_t>(r.status);
        best.mutable_data()[i] = r.best_move;
        win.mutable_data()[i] = r.win_prob;
        diff.mutable_data()[i] = r.expected_score_diff;
        nodes.mutable_data()[i] = r.nodes;
        ms.mutable_data()[i] = r.elapsed_ms;
      }
    });
  }
  py::dict d;
  d["status"] = status;
  d["best_move"] = best;
  d["win_prob"] = win;
  d["expected_score_diff"] = diff;
  d["nodes"] = nodes;
  d["elapsed_ms"] = ms;
  return d;
}

constexpr const char* SYM_MODE_NAMES[] = {"none", "search", "leaf"};

SymMode parse_sym_mode(const std::string& v) {
  for (int i = 0; i < 3; ++i)
    if (v == SYM_MODE_NAMES[i]) return static_cast<SymMode>(i);
  throw py::value_error("sym_mode は \"none\"・\"search\"・\"leaf\"");
}

// 探索のセッション（docs/SEARCH.md §3）。collect の後は apply まで collect・set_root を受けない。
struct PySearchSession {
  SearchSession s;
  bool awaiting_apply = false;
  std::vector<int64_t> offsets;  // 直前の束の legal_offsets

  explicit PySearchSession(const SearchConfig& cfg) : s(checked(cfg)) {}
  static const SearchConfig& checked(const SearchConfig& cfg) {
    if (const char* err = cfg.invalid()) throw py::value_error(err);
    return cfg;
  }

  void check_slot(int slot) const { need(slot >= 0 && slot < s.num_slots(), "slot が範囲外"); }

  void set_root(int slot, const Game& g, int simulations, bool noise, uint64_t seed) {
    if (awaiting_apply) throw std::runtime_error("collect の後は apply を先に呼ぶ");
    check_slot(slot);
    need(g.s.phase == AWAIT_MOVE, "根は AWAIT_MOVE の局面");
    need(simulations >= 1, "simulations は1以上");
    s.set_root(slot, g.s, simulations, noise, seed);
  }

  py::dict collect() {
    if (awaiting_apply) throw std::runtime_error("collect の後は apply を先に呼ぶ");
    int B, T;
    {
      py::gil_scoped_release release;
      B = s.collect();
      T = s.tokens_needed();
    }
    Outputs out(B, T, false);
    Arr<int64_t> off(B + 1);
    s.legal_offsets(off.mutable_data());
    offsets.assign(off.data(), off.data() + B + 1);
    Arr<int32_t> ids(static_cast<py::ssize_t>(offsets.back())), slot_of(B);
    Arr<uint8_t> phase(B), sym(B);
    {
      int32_t* ids_p = ids.mutable_data();
      int32_t* slot_p = slot_of.mutable_data();
      uint8_t* phase_p = phase.mutable_data();
      uint8_t* sym_p = sym.mutable_data();
      py::gil_scoped_release release;
      s.encode(T, [&](int i) { return out.row(i, T); }, offsets.data(), ids_p, phase_p, sym_p, slot_p);
    }
    awaiting_apply = true;
    py::dict d;
    d["tokens"] = out.tokens;
    d["coords"] = out.coords;
    d["features"] = out.features;
    d["n_tokens"] = out.n_tokens;
    d["n_frontier"] = out.n_frontier;
    d["globals"] = out.globals;
    d["legal_ids"] = ids;
    d["legal_offsets"] = off;
    d["phase"] = phase;
    d["sym"] = sym;
    d["slots"] = slot_of;
    return d;
  }

  Arr<int32_t> apply(const Arr<float>& priors, const Arr<float>& values) {
    if (!awaiting_apply) throw std::runtime_error("apply の前に collect を呼ぶ");
    const py::ssize_t B = static_cast<py::ssize_t>(offsets.size()) - 1;
    need(priors.ndim() == 1 && priors.size() == offsets.back(), "priors の長さが legal_ids と違う");
    need(values.ndim() == 1 && values.size() == B, "values の長さが葉の数と違う");
    for (py::ssize_t i = 0; i < priors.size(); ++i)
      need(std::isfinite(priors.data()[i]) && priors.data()[i] >= 0, "priors は0以上の有限の値");
    for (py::ssize_t i = 0; i < B; ++i)
      need(values.data()[i] >= -1 && values.data()[i] <= 1, "values は [-1, 1]");
    std::vector<int32_t> fin;
    {
      py::gil_scoped_release release;
      fin = s.apply(priors.data(), offsets.data(), values.data());
    }
    awaiting_apply = false;
    return Arr<int32_t>(static_cast<py::ssize_t>(fin.size()), fin.data());
  }

  const SearchSlot& root(int slot) const {
    check_slot(slot);
    return s.slot(slot);
  }
  // 根の辺（gen_moves の順）。根を評価する前は空。
  std::pair<const Edge*, int> root_edges(int slot) const {
    const SearchSlot& r = root(slot);
    if (!r.root_evaluated()) return {nullptr, 0};
    return {r.edges.data() + r.nodes[0].first_edge, r.nodes[0].n_edges};
  }
  template <class T, class F>
  Arr<T> per_edge(int slot, F f) const {
    auto [e, n] = root_edges(slot);
    Arr<T> a(n);
    for (int k = 0; k < n; ++k) a.mutable_data()[k] = f(e[k]);
    return a;
  }

  // 診断用の木の統計（docs/SEARCH.md §3「木の統計」）。呼ばれたときに木をたどって数える。探索の動作は変えない。
  py::dict tree_stats(int slot) const {
    const SearchSlot& r = root(slot);
    auto [root_e, n_root] = root_edges(slot);
    Arr<int32_t> children(n_root), child_max(n_root);
    for (int k = 0; k < n_root; ++k) {
      int32_t best = 0;
      for (int c = root_e[k].child; c >= 0; c = r.nodes[c].sibling) best = std::max(best, r.nodes[c].n);
      children.mutable_data()[k] = root_e[k].n_children;
      child_max.mutable_data()[k] = best;
    }
    // 子は親より後に作られるので、添字の順に1回たどれば深さが決まる。
    std::vector<int> depth(n_root ? r.nodes.size() : 0, 0);
    std::vector<std::array<int64_t, 4>> per;  // 節点・訪問済みの辺・訪問数・子の数
    for (size_t i = 0; i < depth.size(); ++i) {
      const Node& d = r.nodes[i];
      if (depth[i] >= static_cast<int>(per.size())) per.resize(depth[i] + 1, {0, 0, 0, 0});
      auto& a = per[depth[i]];
      ++a[0];
      for (int k = d.first_edge; k < d.first_edge + d.n_edges; ++k) {
        const Edge& e = r.edges[k];
        a[1] += e.n > 0;
        a[2] += e.n;
        a[3] += e.n_children;
        for (int c = e.child; c >= 0; c = r.nodes[c].sibling) depth[c] = depth[i] + 1;
      }
    }
    const py::ssize_t D = static_cast<py::ssize_t>(per.size());
    Arr<int64_t> cols[4] = {Arr<int64_t>(D), Arr<int64_t>(D), Arr<int64_t>(D), Arr<int64_t>(D)};
    for (py::ssize_t d = 0; d < D; ++d)
      for (int j = 0; j < 4; ++j) cols[j].mutable_data()[d] = per[d][j];
    py::dict out;
    out["root_children"] = children;
    out["root_child_max"] = child_max;
    out["depth_nodes"] = cols[0];
    out["depth_edges"] = cols[1];
    out["depth_visits"] = cols[2];
    out["depth_children"] = cols[3];
    return out;
  }
};

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "ccarcassonne のコア";
  m.attr("AWAIT_DRAW") = static_cast<int>(AWAIT_DRAW);
  m.attr("AWAIT_MOVE") = static_cast<int>(AWAIT_MOVE);
  m.attr("OVER") = static_cast<int>(OVER);
  m.attr("NUM_TYPES") = NUM_TYPES;
  m.attr("START_TYPE") = START_TYPE;
  m.attr("OBSERVATION_VERSION") = OBSERVATION_VERSION;
  m.attr("RULES_VERSION") = RULES_VERSION;
  m.def(
      "winners",
      [](const Arr<int32_t>& final_scores) {
        need(final_scores.ndim() == 2 && final_scores.shape(1) == 2, "final_scores は [G,2]");
        const py::ssize_t n = final_scores.shape(0);
        py::array_t<int8_t> out(n);
        auto f = final_scores.unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) out.mutable_data()[i] = static_cast<int8_t>(winner_by_margin(f(i, 0) - f(i, 1)));
        return out;
      },
      py::arg("final_scores"));
  m.attr("OBSERVATION_FINGERPRINT") = observation_fingerprint();

  m.def("token_feature_names", &token_feature_names);
  m.def("global_feature_names", &global_feature_names);
  m.def("transform_type", [](int type, int sym) {
    need(type >= 0 && type < NUM_TYPES, "種類の番号が範囲外");
    need(sym >= 0 && sym < NUM_SYMS, "sym は 0〜7");
    return transform_type(type, sym);
  });
  m.def("transform_move", [](uint32_t mv, int type, int sym) {
    need(type >= 0 && type < NUM_TYPES, "種類の番号が範囲外");
    need(sym >= 0 && sym < NUM_SYMS, "sym は 0〜7");
    need((mv >> 22) == 0 && move_rot(mv) < NUM_ROT[type] && move_slot(mv) < NUM_SLOTS &&
             SYM_SLOT[type][move_rot(mv)][sym][move_slot(mv)] >= 0,
         "この種類の手ではない");
    return transform_move(mv, type, sym);
  });
  m.def("encode", &encode, py::arg("states"), py::arg("syms"), py::arg("T"), py::arg("threads") = 0);
  m.def("encode_positions", &encode_positions, py::arg("games"), py::arg("game_index"), py::arg("ply"),
        py::arg("phase"), py::arg("syms"), py::arg("T"), py::arg("threads") = 0);
  m.def("play_greedy_games", &play_greedy_games, py::arg("n"), py::arg("seed"), py::arg("epsilon") = 0.0,
        py::arg("meeple_cost") = 0.0, py::arg("threads") = 0);
  m.def(
      "greedy_move",
      [](const Game& g, Rng& rng, double epsilon, double meeple_cost) {
        need(g.s.phase == AWAIT_MOVE, "置く局面ではない");
        need(epsilon >= 0 && epsilon <= 1, "epsilon は 0〜1");
        return greedy_move(g.s, rng, epsilon, meeple_cost);
      },
      py::arg("game"), py::arg("rng"), py::arg("epsilon") = 0.0, py::arg("meeple_cost") = 0.0);

  m.def("best_move_by", &best_move_by_py, py::arg("game"), py::arg("weights"));
  m.def("best_move_by_batch", &best_move_by_batch, py::arg("games"), py::arg("weights"), py::arg("threads") = 0);
  m.def("random_playouts", &random_playouts, py::arg("game"), py::arg("n"), py::arg("seed"), py::arg("threads") = 0);

  m.attr("PROVEN_WIN") = static_cast<int>(SolveStatus::PROVEN_WIN);
  m.attr("PROVEN_LOSS") = static_cast<int>(SolveStatus::PROVEN_LOSS);
  m.attr("SOLVED") = static_cast<int>(SolveStatus::SOLVED);
  m.attr("TIMEOUT") = static_cast<int>(SolveStatus::TIMEOUT);
  m.attr("UNPROVEN") = static_cast<int>(SolveStatus::UNPROVEN);
  m.def("solve", &solve_py, py::arg("game"), py::arg("max_ms"), py::arg("threads"), py::arg("max_nodes") = 0,
        py::arg("exact") = true, py::arg("score_diff") = true, py::arg("prune") = true, py::arg("moves") = py::none());
  m.def("solve_batch", &solve_batch, py::arg("games"), py::arg("max_ms"), py::arg("threads"), py::arg("max_nodes") = 0,
        py::arg("exact") = true, py::arg("score_diff") = true);

  py::class_<SearchConfig>(m, "SearchConfig")
      .def(py::init([](int slots, int leaf_batch, int threads, double c_puct, double fpu_reduction, double vl_penalty,
                       double pw_c, double pw_alpha, double dirichlet_total_alpha, double dirichlet_epsilon, const std::string& sym_mode,
                       int token_multiple, bool root_expand_all) {
             return SearchConfig{slots, leaf_batch, threads, c_puct, fpu_reduction, vl_penalty, pw_c, pw_alpha,
                                 dirichlet_total_alpha, dirichlet_epsilon, parse_sym_mode(sym_mode), token_multiple,
                                 root_expand_all};
           }),
           py::kw_only(), py::arg("slots") = 1, py::arg("leaf_batch") = 8, py::arg("threads") = 0,
           py::arg("c_puct") = 0.25, py::arg("fpu_reduction") = 0.2, py::arg("vl_penalty") = 1.0,
           py::arg("pw_c") = 1.0, py::arg("pw_alpha") = 0.5,
           py::arg("dirichlet_total_alpha") = 10.83, py::arg("dirichlet_epsilon") = 0.25, py::arg("sym_mode") = "search",
           py::arg("token_multiple") = 32, py::arg("root_expand_all") = false)
      .def_readwrite("slots", &SearchConfig::slots)
      .def_readwrite("leaf_batch", &SearchConfig::leaf_batch)
      .def_readwrite("threads", &SearchConfig::threads)
      .def_readwrite("c_puct", &SearchConfig::c_puct)
      .def_readwrite("fpu_reduction", &SearchConfig::fpu_reduction)
      .def_readwrite("vl_penalty", &SearchConfig::vl_penalty)
      .def_readwrite("pw_c", &SearchConfig::pw_c)
      .def_readwrite("pw_alpha", &SearchConfig::pw_alpha)
      .def_readwrite("dirichlet_total_alpha", &SearchConfig::dirichlet_total_alpha)
      .def_readwrite("dirichlet_epsilon", &SearchConfig::dirichlet_epsilon)
      .def_property(
          "sym_mode", [](const SearchConfig& c) { return std::string(SYM_MODE_NAMES[static_cast<int>(c.sym_mode)]); },
          [](SearchConfig& c, const std::string& v) { c.sym_mode = parse_sym_mode(v); })
      .def_readwrite("token_multiple", &SearchConfig::token_multiple)
      .def_readwrite("root_expand_all", &SearchConfig::root_expand_all);

  py::class_<PySearchSession>(m, "SearchSession")
      .def(py::init<const SearchConfig&>(), py::arg("config"))
      .def("set_root", &PySearchSession::set_root, py::arg("slot"), py::arg("game"), py::arg("simulations"),
           py::arg("noise"), py::arg("seed"))
      .def("all_done", [](const PySearchSession& p) { return p.s.all_done(); })
      .def("collect", &PySearchSession::collect)
      .def("apply", &PySearchSession::apply, py::arg("priors"), py::arg("values"))
      .def("root_moves", [](const PySearchSession& p, int slot) { return p.per_edge<uint32_t>(slot, [](const Edge& e) { return e.move; }); })
      .def("root_visits", [](const PySearchSession& p, int slot) { return p.per_edge<int32_t>(slot, [](const Edge& e) { return e.n; }); })
      .def("root_q", [](const PySearchSession& p, int slot) {
        return p.per_edge<float>(slot, [](const Edge& e) { return e.n ? -e.w / e.n : 0.0f; });
      })
      .def("root_priors", [](const PySearchSession& p, int slot) {
        const auto& v = p.root(slot).root_priors;
        return Arr<float>(static_cast<py::ssize_t>(v.size()), v.data());
      })
      .def("root_value", [](const PySearchSession& p, int slot) {
        const SearchSlot& r = p.root(slot);
        return r.root_evaluated() ? r.nodes[0].w / r.nodes[0].n : 0.0f;
      })
      .def("root_raw_value", [](const PySearchSession& p, int slot) { return p.root(slot).raw_value; })
      .def("simulations", [](const PySearchSession& p, int slot) { return p.root(slot).done; })
      .def("tree_stats", &PySearchSession::tree_stats, py::arg("slot"))
      .def("check_tree", [](const PySearchSession& p, int slot) {
        if (p.awaiting_apply) throw std::runtime_error("collect の後は apply を先に呼ぶ");
        std::string err = p.root(slot).check();
        if (!err.empty()) throw std::runtime_error("slot " + std::to_string(slot) + ": " + err);
      });

  m.def("pack_move", [](int x, int y, int rot, int slot) { return pack_move(x, y, rot, slot); });
  m.def("unpack_move", [](uint32_t mv) {
    return std::make_tuple(cell_x(move_cell(mv)), cell_y(move_cell(mv)), move_rot(mv), move_slot(mv));
  });

  py::class_<Rng>(m, "Rng")
      .def(py::init<uint64_t>(), py::arg("seed"))
      .def("below", [](Rng& r, uint32_t n) {
        if (n == 0) throw py::value_error("n は1以上");
        return r.below(n);
      });

  py::class_<Game>(m, "Game")
      .def(py::init<int>(), py::arg("sym") = 0)
      .def("copy", [](const Game& g) { return g; })
      .def("snapshot", [](const Game& g) { return py::bytes(reinterpret_cast<const char*>(&g.s), sizeof(State)); })
      .def_static("from_snapshot",
                  [](py::bytes b) {
                    std::string_view v = b;
                    if (v.size() != sizeof(State)) throw py::value_error("スナップショットの長さが違う");
                    Game g;
                    std::memcpy(&g.s, v.data(), sizeof(State));
                    return g;
                  })
      .def_property_readonly("phase", [](const Game& g) { return static_cast<int>(g.s.phase); })
      .def_property_readonly("player", [](const Game& g) { return static_cast<int>(g.s.player); })
      .def_property_readonly("cur_type", [](const Game& g) { return static_cast<int>(g.s.cur_type); })
      .def_property_readonly("scores", [](const Game& g) { return to_tuple(g.s.score); })
      .def("winner",
           [](const Game& g) {
             g.need(g.s.phase == OVER, "終局していない");
             return winner(g.s);
           })
      .def_property_readonly("supply", [](const Game& g) { return to_tuple(g.s.supply); })
      .def_property_readonly("remaining", [](const Game& g) { return to_tuple(g.s.remaining); })
      .def("tiles",
           [](const Game& g) {
             py::array_t<int32_t> a({static_cast<py::ssize_t>(g.s.n_tiles), py::ssize_t{4}});
             auto r = a.mutable_unchecked<2>();
             for (int t = 0; t < g.s.n_tiles; ++t) {
               r(t, 0) = cell_x(g.s.tile_cell[t]);
               r(t, 1) = cell_y(g.s.tile_cell[t]);
               r(t, 2) = g.s.tile_type[t];
               r(t, 3) = g.s.tile_rot[t];
             }
             return a;
           })
      .def("meeples",
           [](const Game& g) {
             py::ssize_t on = 0;
             for (const auto& row : g.s.meeple_node)
               for (uint16_t node : row) on += node != NO_NODE;
             py::array_t<int32_t> a({on, py::ssize_t{4}});
             auto r = a.mutable_unchecked<2>();
             py::ssize_t n = 0;
             for (int p = 0; p < 2; ++p)
               for (uint16_t node : g.s.meeple_node[p]) {
                 if (node == NO_NODE) continue;
                 int t = g.s.node_tile[node], type = g.s.tile_type[t], rot = g.s.tile_rot[t];
                 r(n, 0) = p;
                 r(n, 1) = cell_x(g.s.tile_cell[t]);
                 r(n, 2) = cell_y(g.s.tile_cell[t]);
                 r(n, 3) = SLOT[type][rot][node - g.s.tile_base[t]];
                 ++n;
               }
             return a;
           })
      .def("placeable_mask", [](const Game& g) { return placeable_mask(g.s); })
      .def("draw",
           [](Game& g, int type) {
             g.check_type(type);
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             g.need(placeable_mask(g.s) >> type & 1, "残っていないか置けない種類");
             draw(g.s, type);
           })
      .def("discard",
           [](Game& g, int type) {
             g.check_type(type);
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             g.need(g.s.remaining[type] > 0, "残っていない種類");
             g.need(!(placeable_mask(g.s) >> type & 1), "置ける種類は捨てられない");
             discard(g.s, type);
           })
      .def("draw_random",
           [](Game& g, Rng& rng) {
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             return draw_random(g.s, rng);
           })
      .def("chance_outcomes",
           [](const Game& g) {
             uint8_t types[NUM_TYPES], weights[NUM_TYPES];
             int n = chance_outcomes(g.s, types, weights);
             return std::make_pair(py::array_t<uint8_t>(n, types), py::array_t<uint8_t>(n, weights));
           })
      .def("legal_moves",
           [](const Game& g) {
             std::array<uint32_t, MAX_MOVES> buf;
             int n = gen_moves(g.s, buf.data());
             return py::array_t<uint32_t>(n, buf.data());
           })
      .def("is_legal", [](const Game& g, uint32_t mv) { return is_legal(g.s, mv); })
      .def("apply",
           [](Game& g, uint32_t mv) {
             g.need(is_legal(g.s, mv), "不正な手");
             apply(g.s, mv);
           })
      .def("apply_trusted", [](Game& g, uint32_t mv) { apply(g.s, mv); })
      .def("projected_scores", [](const Game& g) {
        int out[2];
        projected_scores(g.s, out);
        return std::make_tuple(out[0], out[1]);
      })
      .def("projected_breakdown",
           [](const Game& g) {
             py::array_t<int32_t> a({py::ssize_t{2}, py::ssize_t{BREAKDOWN}});
             projected_breakdown(g.s, reinterpret_cast<int(*)[BREAKDOWN]>(a.mutable_data()));
             return a;
           })
      // ---- UCP（M5。docs/PROTOCOL.md §6）----
      // CPN からの復元: 開始タイルから置いた順に引いて置き直し（盤に残っているミープルだけ）、捨て札を山札から除き、
      // 得点を設定する。hand は種類・-1（引く前）・-2（終局）。
      .def_static(
          "from_public",
          [](const Arr<int32_t>& placements, std::pair<int, int> scores, const Arr<int32_t>& discards, int hand) {
            need(placements.ndim() == 2 && placements.shape(1) == 5, "placements は [n,5]");
            need(discards.ndim() == 1 && discards.size() == NUM_TYPES, "discards は24要素");
            const py::ssize_t n = placements.shape(0);
            need(n >= 1 && n <= MAX_TILES, "置いたタイルの数が範囲外");
            auto p = placements.unchecked<2>();
            need(p(0, 0) == 0 && p(0, 1) == 0 && p(0, 2) == START_TYPE && p(0, 3) == 0 && p(0, 4) == 0,
                 "最初のタイルは開始タイル");
            Game g;
            State& s = g.s;
            for (py::ssize_t i = 1; i < n; ++i) {
              const int x = p(i, 0), y = p(i, 1), type = p(i, 2), rot = p(i, 3), slot = p(i, 4);
              need(s.phase == AWAIT_DRAW, "途中で終局している");
              need(type >= 0 && type < NUM_TYPES, "種類の番号が範囲外");
              need(placeable_mask(s) >> type & 1, "残っていないか置けない種類");
              need(x >= -71 && x <= 71 && y >= -71 && y <= 71 && rot >= 0 && rot < 4 && slot >= 0 && slot < NUM_SLOTS,
                   "手が範囲外");
              draw(s, type);
              const uint32_t mv = pack_move(x, y, rot, slot);
              need(is_legal(s, mv), "置けない配置");
              apply(s, mv);
            }
            const int32_t* d = discards.data();
            for (int t = 0; t < NUM_TYPES; ++t) need(d[t] >= 0, "捨て札の枚数が負");
            if (hand == -2) {
              int placed[NUM_TYPES] = {};
              for (int t = 0; t < s.n_tiles; ++t) ++placed[s.tile_type[t]];
              for (int t = 0; t < NUM_TYPES; ++t)
                need(d[t] == TYPE_COUNT[t] - placed[t], "終局の捨て札は置かなかった残り全部");
              if (s.phase != OVER) detail::finish<false>(s, nullptr);
            } else {
              need(s.phase == AWAIT_DRAW, "終局している");
              for (int t = 0; t < NUM_TYPES; ++t) {
                need(d[t] <= s.remaining[t], "捨て札が残りより多い");
                s.remaining[t] = static_cast<uint8_t>(s.remaining[t] - d[t]);
                s.n_remaining = static_cast<uint8_t>(s.n_remaining - d[t]);
              }
              need(placeable_mask(s) != 0, "置けるタイルが残っていない（終局のはず）");
              if (hand >= 0) {
                need(hand < NUM_TYPES && (placeable_mask(s) >> hand & 1), "手持ちが残っていないか置けない種類");
                draw(s, hand);
              } else {
                need(hand == -1, "hand は種類・-1・-2");
              }
            }
            need(scores.first >= 0 && scores.first <= INT16_MAX && scores.second >= 0 && scores.second <= INT16_MAX,
                 "得点が範囲外");
            s.score[0] = static_cast<int16_t>(scores.first);
            s.score[1] = static_cast<int16_t>(scores.second);
            return g;
          },
          py::arg("placements"), py::arg("scores"), py::arg("discards"), py::arg("hand"));

  m.attr("TYPE_LETTERS") = std::string(TYPE_LETTERS);
  m.def("tile_table", [] {
    py::dict d;
    d["count"] = py::array_t<uint8_t>(NUM_TYPES, TYPE_COUNT);
    d["num_rot"] = py::array_t<uint8_t>(NUM_TYPES, NUM_ROT);
    d["num_pieces"] = py::array_t<uint8_t>({NUM_TYPES, 4}, &NUM_PIECES[0][0]);
    d["kind"] = py::array_t<uint8_t>({NUM_TYPES, 4, MAX_PIECES}, &KIND[0][0][0]);
    d["side_mask"] = py::array_t<uint8_t>({NUM_TYPES, 4, MAX_PIECES}, &SIDE_MASK[0][0][0]);
    d["half_mask"] = py::array_t<uint8_t>({NUM_TYPES, 4, MAX_PIECES}, &HALF_MASK[0][0][0]);
    d["slot"] = py::array_t<uint8_t>({NUM_TYPES, 4, MAX_PIECES}, &SLOT[0][0][0]);
    return d;
  });
}
