// 終盤の読み切り（docs/SOLVER.md）。ヘッダだけ。置換表なし、深さごとに局面の複製を1つ。
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include "engine.h"

namespace ccarcassonne {

enum class SolveStatus : int { PROVEN_WIN = 0, PROVEN_LOSS = 1, SOLVED = 2, TIMEOUT = 3, UNPROVEN = 4 };

constexpr int SOLVE_MAX_DECK = 10;   // U が int64 に収まる山札の上限
constexpr int64_t SOLVE_DMAX = 1023; // |終局の得点差| の上限（1人が取れる点は 396 以下）

struct SolveConfig {
  int64_t max_ms = 0;            // 0 は無制限
  int64_t max_nodes = 0;         // 0 は無制限（全スレッドの合計）
  int threads = 1;               // 0 は全コア
  bool exact = true;             // false は証明だけ
  bool score_diff = true;        // false は期待得点差（辞書式の2回目）を求めない
  bool prune = true;             // false は α-β・値の端・Star1 の打ち切りをしない（検証用）
  std::vector<uint32_t> moves;   // 根で読む手（空なら全合法手）。合法であること
};

struct SolveResult {
  SolveStatus status = SolveStatus::TIMEOUT;
  int64_t best_move = -1;
  double win_prob = std::numeric_limits<double>::quiet_NaN();
  double expected_score_diff = std::numeric_limits<double>::quiet_NaN();
  int64_t nodes = 0;
  double elapsed_ms = 0;
};

namespace solver_detail {

using Clock = std::chrono::steady_clock;
constexpr int64_t TICK = 1024;

struct Stop {};

struct Shared {
  Clock::time_point deadline;
  bool has_deadline = false;
  int64_t max_nodes = 0;
  std::atomic<int64_t> nodes{0};
  std::atomic<bool> stop{false};
};

// 手を「置いた後の今終局したときの得点差（手番の人から見て）が大きい順、同じなら手の番号の昇順」に並べる鍵。
inline uint64_t order_key(const State& s, uint32_t m, State& scratch) {
  const int mover = s.player;
  scratch = s;
  apply(scratch, m);
  int p[2];
  projected_scores(scratch, p);
  const int64_t diff = p[mover] - p[mover ^ 1];
  return (static_cast<uint64_t>(SOLVE_DMAX * 4 - diff) << 32) | m;
}

// スレッドごとの作業場所。値はすべて根の手番 me から見る（docs/SOLVER.md「値の表し方」）。
// dmax = 0 は W だけ（U = W）、SOLVE_DMAX は辞書式（U = W·big + D）。
struct Worker {
  Shared* sh = nullptr;
  int me = 0;
  bool prune = true;
  int deck = 0;
  int64_t dmax = 0, big = 1;
  int64_t fact[SOLVE_MAX_DECK + 1] = {};
  int depth = 0;
  std::unique_ptr<State[]> st;       // 深さごとの局面
  std::unique_ptr<uint64_t[]> keys;  // 深さごとの手の並び（MAX_MOVES 個ずつ）
  int64_t local = 0;                 // まだ共有の数へ足していない節点

  Worker(Shared* shared, int root_player, int deck_, bool prune_)
      : sh(shared), me(root_player), prune(prune_), deck(deck_) {
    fact[0] = 1;
    for (int i = 1; i <= SOLVE_MAX_DECK; ++i) fact[i] = fact[i - 1] * i;
    depth = 2 * deck + 3;
    st.reset(new State[depth]);
    keys.reset(new uint64_t[static_cast<size_t>(depth) * MAX_MOVES]);
  }

  void flush() {
    const int64_t total = sh->nodes.fetch_add(local) + local;
    local = 0;
    if (sh->stop.load(std::memory_order_relaxed) || (sh->max_nodes > 0 && total > sh->max_nodes) ||
        (sh->has_deadline && Clock::now() > sh->deadline)) {
      sh->stop.store(true);
      throw Stop{};
    }
  }
  void tick() {
    if (++local >= TICK) flush();
  }

  void set_lexicographic(bool lex) {
    dmax = lex ? SOLVE_DMAX : 0;
    big = 2 * dmax * fact[deck] + 1;
  }
  int64_t lo(int n) const { return -dmax * fact[n]; }
  int64_t hi(int n) const { return fact[n] * (big + dmax); }
  // 終局の得点差 d（me から見る）の勝者。
  int winner_of(int64_t d) const { return winner_by_margin(me == 0 ? d : -d); }
  // 終局の得点差 d（me から見る）の、山札 0 枚での値（W は勝ち 1・負け 0）。
  int64_t final_u(int64_t d) const { return (winner_of(d) == me ? big : 0) + (dmax ? d : 0); }
  int64_t terminal_u(const State& s) const { return fact[s.n_remaining] * final_u(s.score[me] - s.score[me ^ 1]); }

  // 深さ k の局面の合法手を並べて keys(k) に入れ、数を返す。
  int ordered_moves(int k) {
    uint32_t moves[MAX_MOVES];
    const int n = gen_moves(st[k], moves);
    uint64_t* key = keys.get() + static_cast<size_t>(k) * MAX_MOVES;
    for (int i = 0; i < n; ++i) key[i] = order_key(st[k], moves[i], st[k + 1]);
    std::sort(key, key + n);
    return n;
  }
  uint32_t key_move(int k, int i) const { return static_cast<uint32_t>(keys[static_cast<size_t>(k) * MAX_MOVES + i]); }

  // 最後の1手（山札が空）の専用経路: 合法手を置いて終局させ、手番の人の得点差が最大の手の、me から見た得点差。
  // stop(d) が真になったら（それ以上は要らない）その時点の最善を返す。
  template <class StopAt>
  int64_t last_move_diff(int k, StopAt stop) {
    const State& s = st[k];
    State& c = st[k + 1];
    uint32_t moves[MAX_MOVES];
    const int n = gen_moves(s, moves);
    const int64_t sign = s.player == me ? 1 : -1;
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int i = 0; i < n; ++i) {
      c = s;
      apply(c, moves[i]);
      tick();
      best = std::max<int64_t>(best, sign * (c.score[me] - c.score[me ^ 1]));
      if (stop(sign * best)) break;
    }
    return sign * best;
  }

  // ---- 証明: target の必勝か ----
  bool prove(int k, int target) {
    State& s = st[k];
    if (s.phase == OVER) return winner(s) == target;
    if (s.phase == AWAIT_DRAW) {
      const uint32_t mask = placeable_mask(s);
      for (int t = 0; t < NUM_TYPES; ++t) {
        if (!s.remaining[t]) continue;
        State& c = st[k + 1];
        c = s;
        if (mask >> t & 1)
          draw(c, t);
        else
          discard(c, t);
        tick();
        if (!prove(k + 1, target)) return false;
      }
      return true;
    }
    const bool mine = s.player == target;
    if (s.n_remaining == 0)  // target の手番なら勝てば十分、相手の手番なら target が勝たない手が1つあれば十分
      return winner_of(last_move_diff(k, [&](int64_t d) { return (winner_of(d) == target) == mine; })) == target;
    // target の手番は勝つ手を早く見つけるために並べ替える。相手の手番は勝たれない手を探すのも同じ並べ替えが効く
    const int n = ordered_moves(k);
    for (int i = 0; i < n; ++i) {
      State& c = st[k + 1];
      c = s;
      apply(c, key_move(k, i));
      tick();
      if (prove(k + 1, target) == mine) return mine;
    }
    return !mine;
  }

  // ---- 厳密値: U（fail-soft の α-β と Star1） ----
  int64_t value(int k, int64_t alpha, int64_t beta) {
    State& s = st[k];
    if (s.phase == OVER) return terminal_u(s);
    const int n = s.n_remaining;
    if (s.phase == AWAIT_DRAW) return chance(k, n, alpha, beta);
    const bool maxi = s.player == me;
    if (!prune) alpha = lo(n) - 1, beta = hi(n) + 1;
    if (n == 0)
      return final_u(last_move_diff(k, [&](int64_t d) {
        const int64_t u = final_u(d);
        return prune && (maxi ? u >= beta || u >= hi(0) : u <= alpha || u <= lo(0));
      }));
    int64_t best = maxi ? lo(n) - 1 : hi(n) + 1;
    const int m = ordered_moves(k);
    for (int i = 0; i < m; ++i) {
      State& c = st[k + 1];
      c = s;
      apply(c, key_move(k, i));
      tick();
      if (maxi) {
        best = std::max(best, value(k + 1, std::max(alpha, best), beta));
        if (prune && (best >= beta || best >= hi(n))) break;
      } else {
        best = std::min(best, value(k + 1, alpha, std::min(beta, best)));
        if (prune && (best <= alpha || best <= lo(n))) break;
      }
    }
    return best;
  }

  static int64_t floor_div(int64_t a, int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); }
  static int64_t ceil_div(int64_t a, int64_t b) { return -floor_div(-a, b); }

  int64_t chance(int k, int n, int64_t alpha, int64_t beta) {
    const State& s = st[k];
    const uint32_t mask = placeable_mask(s);
    const int64_t lc = lo(n - 1), uc = hi(n - 1);
    int64_t sum = 0, rest = n;
    for (int t = 0; t < NUM_TYPES; ++t) {
      const int64_t c = s.remaining[t];
      if (!c) continue;
      rest -= c;
      State& child = st[k + 1];
      child = s;
      if (mask >> t & 1)
        draw(child, t);
      else
        discard(child, t);
      tick();
      int64_t a = lc - 1, b = uc + 1;
      if (prune) {
        a = std::max(a, floor_div(alpha - sum - rest * uc, c));
        b = std::min(b, ceil_div(beta - sum - rest * lc, c));
      }
      const int64_t v = value(k + 1, a, b);
      sum += c * v;
      if (prune && v <= a) return sum + rest * uc;
      if (prune && v >= b) return sum + rest * lc;
    }
    return sum;
  }
};

// 根の手 i = 0..n-1 を、workers 本のスレッドで fn(worker, i) に配る（次の手を取る作業の列）。
// skip(i) が真の手は取らない。Stop はスレッドの中で受け、sh.stop に残る。
template <class F, class Skip>
inline void run_root(std::vector<Worker>& ws, int n, F fn, Skip skip) {
  std::atomic<int> next{0};
  auto loop = [&](Worker& w) {
    try {
      for (int i; (i = next.fetch_add(1)) < n;) {
        if (w.sh->stop.load(std::memory_order_relaxed)) throw Stop{};
        if (!skip(i)) fn(w, i);
      }
      w.sh->nodes.fetch_add(w.local);
      w.local = 0;
    } catch (Stop&) {
      w.sh->nodes.fetch_add(w.local);
      w.local = 0;
      w.sh->stop.store(true);
    }
  };
  const int k = std::min<int>(static_cast<int>(ws.size()), n);
  if (k <= 1) {
    loop(ws[0]);
    return;
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < k; ++t) pool.emplace_back(loop, std::ref(ws[t]));
  for (auto& th : pool) th.join();
}

// 根の各手の値（並べた順）。窓の下限 floor から始め、各スレッドは自分が見た最善へ下限を上げる。下限以下で打ち切られた
// 手は lo − 1 のまま。並べた順で最初の最善の手は、割り当てに依らず厳密に求まる（docs/SOLVER.md「手順」3）。
// floor が lo − 1 より小さいか、打ち切らないときは lo − 1 から。
template <class Enter>
inline std::vector<int64_t> root_values(std::vector<Worker>& ws, int n, Enter enter, bool prune, int64_t floor) {
  const int deck = ws[0].deck;
  const int64_t lo = ws[0].lo(deck), hi = ws[0].hi(deck);
  if (floor < lo - 1 || !prune) floor = lo - 1;
  std::vector<int64_t> val(n, lo - 1);
  std::vector<int64_t> low(ws.size(), floor);
  run_root(
      ws, n,
      [&](Worker& w, int i) {
        int64_t& l = low[&w - ws.data()];
        enter(w, i);
        const int64_t v = w.value(0, l, hi + 1);
        if (v > l) {
          val[i] = v;
          if (prune) l = v;
        }
      },
      [](int) { return false; });
  return val;
}

// 最大の値の、最初の添字。
inline int best_index(const std::vector<int64_t>& val) {
  int bi = 0;
  for (int i = 1; i < static_cast<int>(val.size()); ++i)
    if (val[i] > val[bi]) bi = i;
  return bi;
}

}  // namespace solver_detail

// AWAIT_MOVE の局面で、山札が SOLVE_MAX_DECK 枚以下であること。
inline SolveResult solve(const State& root, const SolveConfig& cfg) {
  using namespace solver_detail;
  const auto t0 = Clock::now();
  Shared sh;
  sh.max_nodes = cfg.max_nodes;
  if (cfg.max_ms > 0) {
    sh.has_deadline = true;
    sh.deadline = t0 + std::chrono::milliseconds(cfg.max_ms);
  }
  const int me = root.player, deck = root.n_remaining;

  // 根の手を並べる
  std::vector<uint32_t> moves = cfg.moves;
  if (moves.empty()) {
    moves.resize(MAX_MOVES);
    moves.resize(gen_moves(root, moves.data()));
  }
  const int n = static_cast<int>(moves.size());
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int workers = std::max(1, std::min(n, cfg.threads > 0 ? cfg.threads : hw));
  std::vector<Worker> ws;
  ws.reserve(workers);
  for (int w = 0; w < workers; ++w) ws.emplace_back(&sh, me, deck, cfg.prune);
  Worker& w0 = ws[0];
  std::vector<uint64_t> key(n);
  State scratch;
  for (int i = 0; i < n; ++i) key[i] = order_key(root, moves[i], scratch);
  std::sort(key.begin(), key.end());
  std::vector<uint32_t> order(n);
  for (int i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(key[i]);
  auto enter = [&](Worker& w, int i) {
    w.st[0] = root;
    apply(w.st[0], order[i]);
    w.tick();
  };

  SolveResult res;
  auto finish = [&](SolveResult r) {
    r.nodes = sh.nodes.load();
    r.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return r;
  };

  // 1. 必勝の証明: 並べた順で最初の勝ちの手
  std::atomic<int> found{n};
  run_root(
      ws, n,
      [&](Worker& w, int i) {
        enter(w, i);
        if (w.prove(0, me)) {
          int cur = found.load();
          while (i < cur && !found.compare_exchange_weak(cur, i)) {
          }
        }
      },
      [&](int i) { return i > found.load(); });
  if (sh.stop) return finish(res);
  const bool win = found.load() < n;

  // 2. 必敗の証明: 全部の手で相手の必勝
  std::atomic<bool> loss{!win};
  if (!win)
    run_root(
        ws, n,
        [&](Worker& w, int i) {
          enter(w, i);
          if (!w.prove(0, me ^ 1)) loss.store(false);
        },
        [&](int) { return !loss.load(); });
  if (sh.stop) return finish(res);

  const int64_t fr = w0.fact[deck];
  int bi = win ? found.load() : 0;
  int64_t wnum = win ? fr : 0;  // 勝つ確率の分子（分母 r!）
  if (!win && !loss) {
    if (!cfg.exact) {
      res.status = SolveStatus::UNPROVEN;
      return finish(res);
    }
    // 3. 勝つ確率の厳密値
    const std::vector<int64_t> val = root_values(ws, n, enter, cfg.prune, -1);
    if (sh.stop) return finish(res);
    bi = best_index(val);
    wnum = val[bi];
  }
  res.status = wnum == fr ? SolveStatus::PROVEN_WIN : wnum == 0 ? SolveStatus::PROVEN_LOSS : SolveStatus::SOLVED;
  res.best_move = order[bi];
  res.win_prob = static_cast<double>(wnum) / static_cast<double>(fr);
  if (!cfg.exact || !cfg.score_diff) return finish(res);

  // 4. 同値の選び分け（辞書式。W が最善に届かない手は窓の下限で打ち切る）
  for (Worker& w : ws) w.set_lexicographic(true);
  const std::vector<int64_t> val = root_values(ws, n, enter, cfg.prune, wnum * w0.big - SOLVE_DMAX * fr - 1);
  if (sh.stop) return finish(res);
  bi = best_index(val);
  const int64_t u = val[bi];
  const int64_t dnum = u - wnum * w0.big;
  if (dnum < -SOLVE_DMAX * fr || dnum > SOLVE_DMAX * fr) std::abort();  // W が手順 2・3 と食い違う（起きない）
  res.best_move = order[bi];
  res.expected_score_diff = static_cast<double>(dnum) / static_cast<double>(fr);
  return finish(res);
}

}  // namespace ccarcassonne
