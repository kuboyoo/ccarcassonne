// carcassonne-research との比較用（docs/BENCHMARK.md）。エンジン本体は変えない。
// - 乱択の対局を2つの方針で: 全合法手から一様（bench_playout と同じ）と、先方のロールアウトと同じ方針
//   （配置は一様、手持ちがあれば確率 0.3 でミープル、置き場所は置ける断片から一様）
// - 合法手生成（全合法手）: 乱択の対局の全局面での1回あたりの時間（生成あり／なしの同じ対局の差）
// 使い方: bench_compare [秒数=2]
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "ccarcassonne/engine.h"

using namespace ccarcassonne;
using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// 先方の fast.random_move と同じ分布。gen_moves は配置ごとに「置かない手（slot 0）→ ミープルの手」の順に並ぶ。
static uint32_t research_move(const State& s, Rng& rng, double meeple_prob) {
  uint32_t buf[MAX_MOVES];
  int start[MAX_MOVES];
  const int n = gen_moves(s, buf);
  int k = 0;
  for (int i = 0; i < n; ++i)
    if (move_slot(buf[i]) == 0) start[k++] = i;
  const int j = static_cast<int>(rng.below(k));
  const int b = start[j], e = j + 1 < k ? start[j + 1] : n;
  if (e - b > 1 && uniform01(rng) < meeple_prob) return buf[b + 1 + rng.below(e - b - 1)];
  return buf[b];
}

template <class Pick>
static void playout(const char* name, double secs, Pick pick) {
  Rng rng(1);
  long games = 0, moves = 0;
  long long checksum = 0;
  const auto t0 = Clock::now();
  double dt = 0;
  while ((dt = seconds_since(t0)) < secs) {
    for (int k = 0; k < 100; ++k) {
      State s;
      init(s);
      while (s.phase != OVER) {
        draw_random(s, rng);
        apply(s, pick(s, rng));
        ++moves;
      }
      checksum += s.score[0] - s.score[1];
      ++games;
    }
  }
  std::printf("%s: %.0f moves/s, %.0f games/s (%.1f moves/game, checksum %lld)\n", name, moves / dt, games / dt,
              double(moves) / games, checksum);
}

// 同じ対局（同じ乱数）を、各局面で gen_moves を呼ぶ／呼ばないで2回打ち、差を局面の数で割る。
static double play_games(int games, bool gen, long& positions, long& legal) {
  static uint32_t buf[MAX_MOVES];
  Rng rng(7);
  positions = legal = 0;
  const auto t0 = Clock::now();
  for (int g = 0; g < games; ++g) {
    State s;
    init(s);
    while (s.phase != OVER) {
      draw_random(s, rng);
      if (gen) {
        legal += gen_moves(s, buf);
        asm volatile("" : : "r"(buf) : "memory");
      }
      ++positions;
      apply(s, research_move(s, rng, 0.3));
    }
  }
  return seconds_since(t0);
}

int main(int argc, char** argv) {
  const double secs = argc > 1 ? std::atof(argv[1]) : 2.0;
  playout("random playout (uniform over all legal moves)", secs, [](const State& s, Rng& rng) { return random_move(s, rng); });
  playout("random playout (research policy, meeple 0.3)", secs,
          [](const State& s, Rng& rng) { return research_move(s, rng, 0.3); });
  long positions = 0, legal = 0;
  const int games = 20000;
  const double base = play_games(games, false, positions, legal);
  const double with = play_games(games, true, positions, legal);
  std::printf("gen_moves over random-game positions (meeple 0.3): %.1f ns/call, %.1f moves/position (%ld positions)\n",
              (with - base) / positions * 1e9, double(legal) / positions, positions);
  return 0;
}
