// 探索のベンチ（docs/SEARCH.md §5）: 決まった評価器（網なし）で collect＋符号化＋apply の 探索/秒と、1 slot あたりのメモリ。
// スレッド数ごとに common_draws の真と偽を続けて測る。
// 使い方: bench_search [slots=256] [simulations=800] [leaf_batch=8] [スレッド数…（既定 1 8 0）]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ccarcassonne/greedy.h"
#include "ccarcassonne/search.h"
#include "fixed_evaluator.h"

using namespace ccarcassonne;

int main(int argc, char** argv) {
  const int slots = argc > 1 ? std::atoi(argv[1]) : 256;
  const int sims = argc > 2 ? std::atoi(argv[2]) : 800;
  const int leaf_batch = argc > 3 ? std::atoi(argv[3]) : 8;
  std::vector<int> threads;
  for (int i = 4; i < argc; ++i) threads.push_back(std::atoi(argv[i]));
  if (threads.empty()) threads = {1, 8, 0};

  // 中盤（30手目）の局面
  std::vector<State> roots(slots);
  Rng rng(3);
  for (auto& s : roots) {
    init(s);
    for (int k = 0; k < 30; ++k) {
      draw_random(s, rng);
      apply(s, greedy_move(s, rng, 0.3, 1.0));
    }
    draw_random(s, rng);
  }

  std::printf("slots=%d simulations=%d leaf_batch=%d sizeof(Edge)=%zu sizeof(Node)=%zu\n", slots, sims, leaf_batch,
              sizeof(Edge), sizeof(Node));
  for (const int th : threads) for (const bool common : {true, false}) {
    SearchConfig cfg;
    cfg.common_draws = common;
    cfg.slots = slots;
    cfg.threads = th;
    cfg.leaf_batch = leaf_batch;
    SearchSession session(cfg);
    LeafBatch batch;
    long total = 0, leaves = 0, rounds = 0, steps = 0;
    double elapsed = 0;
    while (elapsed < 2.0) {
      for (int i = 0; i < slots; ++i) session.set_root(i, roots[i], sims, true, rounds * slots + i);
      const auto t0 = std::chrono::steady_clock::now();
      while (!session.all_done()) {
        batch.step(session);
        leaves += batch.B;
        ++steps;
      }
      elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      total += static_cast<long>(slots) * sims;
      ++rounds;
    }
    size_t bytes = 0;
    for (int i = 0; i < slots; ++i) {
      const SearchSlot& s = session.slot(i);
      bytes += s.nodes.capacity() * sizeof(Node) + s.edges.capacity() * sizeof(Edge) +
               s.leaves.capacity() * sizeof(Leaf) + s.path.capacity() * sizeof(int32_t) +
               s.legal.capacity() * sizeof(int32_t) + s.root_priors.capacity() * sizeof(float) + sizeof(SearchSlot);
    }
    std::printf("threads=%d common_draws=%d: %.0f simulations/s, %.0f leaves/s, %.1f leaves/collect, memory %.0f KB/slot\n",
                th, common, total / elapsed, leaves / elapsed, static_cast<double>(leaves) / std::max(1L, steps),
                bytes / 1024.0 / slots);
  }
  return 0;
}
