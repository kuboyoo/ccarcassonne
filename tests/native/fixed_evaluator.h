// 自己検査とベンチ用: SearchSession を C++ だけで回す（numpy の代わりに std::vector）。
// 評価器は tests/search_helpers.py の fixed_eval と同じ（一様な事前確率、tanh(得点差 / 10)。観測の globals から求める）。
#pragma once
#include <cmath>
#include <cstring>
#include <vector>

#include "ccarcassonne/search.h"

namespace ccarcassonne {

// 局面 s の価値（s の手番から見た値）。LeafBatch::evaluate と同じ式（観測の globals の 55・56 と同じ値から）。
inline float fixed_value(const State& s) {
  int proj[2];
  projected_scores(s, proj);
  return static_cast<float>(std::tanh((detail::clip8(proj[s.player]) - detail::clip8(proj[s.player ^ 1])) / 10.0));
}

struct LeafBatch {
  int B = 0, T = 0;
  std::vector<uint8_t> tokens, globals, phase, sym;
  std::vector<int8_t> coords;
  std::vector<int16_t> features;
  std::vector<int32_t> n_tokens, n_frontier, legal_ids, slot_of;
  std::vector<int64_t> offsets;
  std::vector<float> priors, values;

  // collect と符号化。
  void collect(SearchSession& s) {
    B = s.collect();
    T = s.tokens_needed();
    tokens.assign(static_cast<size_t>(B) * T * TOKEN_FEATURES, 0);
    coords.assign(static_cast<size_t>(B) * T * 2, 0);
    features.assign(static_cast<size_t>(B) * T * PLACES, -1);
    globals.assign(static_cast<size_t>(B) * GLOBAL_FEATURES, 0);
    n_tokens.assign(B, 0);
    n_frontier.assign(B, 0);
    phase.assign(B, 0);
    sym.assign(B, 0);
    slot_of.assign(B, 0);
    offsets.assign(B + 1, 0);
    s.legal_offsets(offsets.data());
    legal_ids.assign(offsets[B], 0);
    s.encode(
        T,
        [&](int i) {
          return EncodeRow{tokens.data() + static_cast<size_t>(i) * T * TOKEN_FEATURES,
                           coords.data() + static_cast<size_t>(i) * T * 2,
                           features.data() + static_cast<size_t>(i) * T * PLACES,
                           globals.data() + static_cast<size_t>(i) * GLOBAL_FEATURES,
                           &n_tokens[i], &n_frontier[i], nullptr, nullptr, nullptr, nullptr, nullptr};
        },
        offsets.data(), legal_ids.data(), phase.data(), sym.data(), slot_of.data());
  }

  void evaluate() {
    priors.resize(legal_ids.size());
    values.resize(B);
    for (int i = 0; i < B; ++i) {
      const uint8_t* g = globals.data() + static_cast<size_t>(i) * GLOBAL_FEATURES;
      values[i] = static_cast<float>(std::tanh((g[55] - g[56]) / 10.0));
      const int64_t n = offsets[i + 1] - offsets[i];
      for (int64_t k = offsets[i]; k < offsets[i + 1]; ++k) priors[k] = 1.0f / static_cast<float>(n);
    }
  }

  std::vector<int32_t> step(SearchSession& s) {
    collect(s);
    evaluate();
    return s.apply(priors.data(), offsets.data(), values.data());
  }
};

}  // namespace ccarcassonne
