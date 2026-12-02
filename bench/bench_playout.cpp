// 乱択の対局の速さ、局面の複製の時間、sizeof(State)、終局の採点の見込みと線形の評価の1手読み（docs/DESIGN.md §10）。
#include <chrono>
#include <cstdio>
#include <vector>

#include "ccarcassonne/engine.h"
#include "ccarcassonne/greedy.h"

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

  // 中盤（乱択で30手打って引いた後）の局面 256 個（上の計測と別の乱数で、毎回同じ局面）
  Rng mrng(2);
  std::vector<State> mid;
  long n_legal = 0;
  while (mid.size() < 256) {
    State s;
    init(s);
    for (int i = 0; i < 30 && s.phase != OVER; ++i) {
      draw_random(s, mrng);
      apply(s, random_move(s, mrng));
    }
    if (s.phase == OVER) continue;
    draw_random(s, mrng);
    mid.push_back(s);
    n_legal += gen_moves(s, buf);
  }
  long long sink = 0;
  auto per_call = [&](auto fn, long reps) {
    auto t = Clock::now();
    for (long r = 0; r < reps; ++r)
      for (const State& s : mid) sink += fn(s);
    return seconds_since(t) / (reps * mid.size()) * 1e9;
  };
  double ps = per_call([](const State& s) { int p[2]; projected_scores(s, p); return p[0] - p[1]; }, 4000);
  double pb = per_call([](const State& s) { int b[2][BREAKDOWN]; projected_breakdown(s, b); return b[0][0] + b[1][5]; }, 4000);
  const double w[2][LINEAR_FEATURES] = {{1, 1, 1, 1, 1, 1, 0, 0}, {-1, -1, -1, -1, -1, -1, 0, 0}};
  double bm = per_call([&](const State& s) { double v; return best_move_by(s, w, v) + static_cast<long long>(v); }, 20);
  std::printf("mid-game (%zu positions, %.1f moves): projected_scores %.1f ns, projected_breakdown %.1f ns, "
              "best_move_by %.1f us (sink %lld)\n",
              mid.size(), double(n_legal) / mid.size(), ps, pb, bm / 1e3, sink);
  return 0;
}
