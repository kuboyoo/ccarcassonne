// 乱択の対局の速さ、局面の複製の時間、sizeof(State)（docs/DESIGN.md §10）。
#include <chrono>
#include <cstdio>

#include "ccarcassonne/engine.h"

using namespace ccarcassonne;
using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

int main() {
  std::printf("sizeof(State) = %zu bytes\n", sizeof(State));

  Rng rng(1);
  long games = 0, moves = 0;
  long long checksum = 0;
  auto t0 = Clock::now();
  double dt = 0;
  while ((dt = seconds_since(t0)) < 3.0) {
    for (int k = 0; k < 100; ++k) {
      State s;
      init(s);
      while (s.phase != OVER) {
        draw_random(s, rng);
        apply(s, random_move(s, rng));
        ++moves;
      }
      checksum += s.score[0] - s.score[1];
      ++games;
    }
  }
  std::printf("random playout: %.0f moves/s, %.0f games/s (%.1f moves/game, checksum %lld)\n", moves / dt, games / dt,
              double(moves) / games, checksum);

  // 複製: 途中局面を配列へ繰り返しコピーする
  State src;
  init(src);
  for (int i = 0; i < 35; ++i) {
    draw_random(src, rng);
    apply(src, random_move(src, rng));
  }
  static State dst[64];
  const long reps = 20000000;
  t0 = Clock::now();
  for (long i = 0; i < reps; ++i) {
    dst[i & 63] = src;
    asm volatile("" : : "r"(&dst[i & 63]) : "memory");
  }
  std::printf("copy State: %.1f ns\n", seconds_since(t0) / reps * 1e9);

  // 合法手生成（途中局面）
  draw_random(src, rng);
  static uint32_t buf[MAX_MOVES];
  const long greps = 2000000;
  int n = 0;
  t0 = Clock::now();
  for (long i = 0; i < greps; ++i) {
    n = gen_moves(src, buf);
    asm volatile("" : : "r"(buf) : "memory");
  }
  std::printf("gen_moves (mid-game, %d moves): %.1f ns\n", n, seconds_since(t0) / greps * 1e9);
  return 0;
}
