// 立ち上げ用の貪欲法（docs/DESIGN.md §7）。
#pragma once
#include <cstdint>
#include <cstring>

#include "engine.h"

namespace ccarcassonne {

inline double uniform01(Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

// 確率 epsilon で全合法手から一様に選ぶ。そうでなければ、置いた後の「今終局したときの得点差（手番側−相手）
// − meeple_cost × max(0, 減った自分の手持ちのミープル)」が最大の手（同点は一様に乱択）。AWAIT_MOVE の局面であること。
inline uint32_t greedy_move(const State& s, Rng& rng, double epsilon, double meeple_cost) {
  uint32_t moves[MAX_MOVES];
  const int n = gen_moves(s, moves);
  if (epsilon > 0 && uniform01(rng) < epsilon) return moves[rng.below(n)];
  const int me = s.player;
  double best = 0;
  uint32_t ties = 0, pick = moves[0];
  for (int i = 0; i < n; ++i) {
    State c = s;
    apply(c, moves[i]);
    int p[2];
    projected_scores(c, p);
    int spent = s.supply[me] - c.supply[me];
    double v = p[me] - p[me ^ 1] - meeple_cost * (spent > 0 ? spent : 0);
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
