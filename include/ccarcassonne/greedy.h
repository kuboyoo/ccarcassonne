// 立ち上げ用の貪欲法と、線形の評価による1手読み・乱択のプレイアウト（docs/DESIGN.md §7）。
#pragma once
#include <cstdint>
#include <cstring>
#include <limits>

#include "engine.h"

namespace ccarcassonne {

// 確率 epsilon で全合法手から一様に選ぶ。そうでなければ、置いた後の「今終局したときの得点差（手番側−相手）
// − meeple_cost × (置く前の自分の手持ち − 置いた後の自分の手持ち)」（負にもなる）が最大の手（同点は一様に乱択）。AWAIT_MOVE の局面であること。
inline uint32_t greedy_move(const State& s, Rng& rng, double epsilon, double meeple_cost) {
  uint32_t moves[MAX_MOVES];
  const int n = gen_moves(s, moves);
  if (epsilon > 0 && uniform01(rng) < epsilon) return moves[rng.below(n)];
  const int me = s.player;
  double best = 0;
  uint32_t ties = 0, pick = 0;  // 最初の手で必ず上書きする
  for (int i = 0; i < n; ++i) {
    State c = s;
    apply(c, moves[i]);
    int p[2];
    projected_scores(c, p);
    double v = p[me] - p[me ^ 1] - meeple_cost * (s.supply[me] - c.supply[me]);
    if (ties == 0 || v > best) {
      best = v;
      ties = 1;
      pick = moves[i];
    } else if (v == best && rng.below(++ties) == 0) {
      pick = moves[i];
    }
  }
  return pick;
}

// 線形の評価の特徴の数（プレイヤーごと。score、projected_breakdown の [0]〜[5]、supply）。
constexpr int LINEAR_FEATURES = 2 + BREAKDOWN;

// 各合法手を置いた直後の局面（終局なら終局後）の値 Σ_k (w[0][k]·f_自分[k] + w[1][k]·f_相手[k]) が最大の手
// （同値は gen_moves の順で先の手）と、その値。自分は置く側。AWAIT_MOVE の局面であること（docs/DESIGN.md §7）。
inline uint32_t best_move_by(const State& s, const double w[2][LINEAR_FEATURES], double& value) {
  uint32_t moves[MAX_MOVES];
  const int n = gen_moves(s, moves);
  const int me = s.player;
  uint32_t pick = moves[0];
  value = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < n; ++i) {
    State c = s;
    apply(c, moves[i]);
    int b[2][BREAKDOWN];
    projected_breakdown(c, b);
    double f[2][LINEAR_FEATURES];
    for (int p = 0; p < 2; ++p) {
      f[p][0] = c.score[p];
      for (int k = 0; k < BREAKDOWN; ++k) f[p][1 + k] = b[p][k];
      f[p][LINEAR_FEATURES - 1] = c.supply[p];
    }
    double v = 0;
    for (int k = 0; k < LINEAR_FEATURES; ++k) {
      v += w[0][k] * f[me][k];
      v += w[1][k] * f[me ^ 1][k];
    }
    if (i == 0 || v > value) {
      value = v;
      pick = moves[i];
    }
  }
  return pick;
}

// 局面から乱択（引きは draw_random、手は random_move）で終局まで打ち、最終得点差（打ち始めの手番の人 − 相手）を返す。
inline int random_playout(State s, Rng& rng) {
  const int me = s.player;
  while (s.phase != OVER) {
    if (s.phase == AWAIT_DRAW) draw_random(s, rng);
    apply(s, random_move(s, rng));
  }
  return s.score[me] - s.score[me ^ 1];
}

// 1局の棋譜（固定長。play_greedy_games が束へまとめる）。
struct GameRecord {
  uint8_t draws[MAX_TILES];
  uint32_t moves[MAX_TILES];
  uint8_t discards[MAX_TILES];
  uint8_t n_discards[MAX_TILES];  // 手ごとの捨ての数
  int n_moves;
  int16_t score[2];
};

// 貪欲法どうしで1局打つ（epsilon・meeple_cost は席ごと）。引きは draw_random（捨てつき）。捨ては種類の昇順で記録する。
inline void play_greedy_game(uint64_t seed, const double epsilon[2], const double meeple_cost[2], GameRecord& rec) {
  Rng rng(seed);
  State s;
  init(s);
  int nd = 0;
  rec.n_moves = 0;
  while (s.phase != OVER) {
    uint8_t before[NUM_TYPES];
    std::memcpy(before, s.remaining, sizeof before);
    const int t = draw_random(s, rng);
    const int k = rec.n_moves++;
    rec.draws[k] = static_cast<uint8_t>(t);
    rec.n_discards[k] = 0;
    for (int u = 0; u < NUM_TYPES; ++u)
      for (int c = before[u] - s.remaining[u] - (u == t); c > 0; --c) {
        rec.discards[nd++] = static_cast<uint8_t>(u);
        ++rec.n_discards[k];
      }
    rec.moves[k] = greedy_move(s, rng, epsilon[s.player], meeple_cost[s.player]);
    apply(s, rec.moves[k]);
  }
  rec.score[0] = s.score[0];
  rec.score[1] = s.score[1];
}

}  // namespace ccarcassonne
