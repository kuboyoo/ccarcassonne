// 網つきのモンテカルロ木探索（docs/SEARCH.md）。ヘッダだけ。
// 多数の slot（局）を同時に進め、葉をまとめて外の評価器へ渡す（collect → encode → apply）。
// numpy と GIL は src/bindings.cpp。ここは平らなバッファだけを扱う。
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"
#include "observation.h"

namespace ccarcassonne {

// 葉の対称（docs/SEARCH.md §2）: NONE は常に 0、SEARCH は set_root ごとに1つ乱択して全部の葉に、LEAF は葉ごとに乱択。
enum class SymMode : uint8_t { NONE = 0, SEARCH = 1, LEAF = 2 };

// 研究枠（docs/SEARCH.md §2「研究枠」）: 辺の2回目以降の引きの選び方。SAMPLE は共通乱数で標本、PROB は P/(1+N+vl) 最大、
// IMPACT は P·(ε+δ)/(1+N+vl) 最大。
enum class DrawSelect : uint8_t { SAMPLE = 0, PROB = 1, IMPACT = 2 };

struct SearchConfig {
  int slots = 1;
  int leaf_batch = 8;
  int threads = 0;  // 0 は全コア
  double c_puct = 0.25;
  double fpu_reduction = 0.2;
  double vl_penalty = 1.0;  // virtual loss の罰: 選択の Q = Q − vl_penalty · vl / (N + vl)
  double pw_c = 1.0;
  double pw_alpha = 0.5;
  double dirichlet_total_alpha = 10.83;  // α = これ ÷ 合法手の数
  double dirichlet_epsilon = 0.25;
  SymMode sym_mode = SymMode::SEARCH;
  int token_multiple = 32;
  bool root_expand_all = false;  // 根の評価の直後に根の全合法手を1回ずつ訪れる
  // 研究枠（docs/SEARCH.md §2「研究枠」）。既定は今までの探索。
  DrawSelect draw_select = DrawSelect::SAMPLE;
  double draw_impact_eps = 0.05;
  bool exact_leaf = false;  // 置いた直後の山札が残り1枚の辺を厳密値にする

  // 不正なら理由を返す。
  const char* invalid() const {
    if (slots < 1) return "slots は1以上";
    if (leaf_batch < 1 || leaf_batch > 4096) return "leaf_batch は1〜4096";
    if (threads < 0) return "threads は0以上";
    if (token_multiple < 1 || token_multiple > 4096) return "token_multiple は1〜4096";
    if (!(c_puct >= 0) || !std::isfinite(fpu_reduction) || !(pw_c > 0) || !(pw_alpha >= 0 && pw_alpha <= 1))
      return "c_puct・fpu_reduction・pw_c・pw_alpha が範囲外";
    if (!(vl_penalty >= 0) || !std::isfinite(vl_penalty)) return "vl_penalty は0以上の有限値";
    if (!(dirichlet_total_alpha > 0) || !(dirichlet_epsilon >= 0 && dirichlet_epsilon <= 1))
      return "dirichlet_total_alpha は正、dirichlet_epsilon は 0〜1";
    if (!(draw_impact_eps > 0) || !std::isfinite(draw_impact_eps)) return "draw_impact_eps は正の有限値";
    return nullptr;
  }
};

// 辺（手。置いた直後の局面＝確率節点を兼ねる）。W は置いた直後の手番（置いた側の相手）から見た「値 × 訪問数」。
struct Edge {
  uint32_t move : 22;
  uint32_t n_children : 5;
  uint32_t flags : 2;  // EDGE_PENDING・EDGE_TERMINAL
  float prior;
  float w;
  int32_t n;
  int32_t child;  // 最初の子の決定節点（-1 はなし）
  uint16_t vl;    // virtual loss
  int16_t v0;     // 最初の評価 × V0_SCALE（確率節点の値に使う）
};

// 決定節点（タイルを持っている）。W はこの節点の手番から見た値の合計。
struct Node {
  int32_t first_edge;
  int32_t n;
  float w;
  int32_t sibling;  // 同じ辺の次の子（-1 はなし）
  uint16_t n_edges;
  uint16_t vl;
  uint8_t type;     // 引いた種類
  uint8_t pending;  // 評価待ち
  uint8_t weight, total;  // 引く確率 = weight / total（子を作るときの chance_outcomes。根は 0/0）
};

static_assert(sizeof(Edge) == 24 && sizeof(Node) == 24, "辺と節点は24バイト");

constexpr uint8_t EDGE_PENDING = 1, EDGE_TERMINAL = 2;
constexpr float V0_SCALE = 32767.0f;

inline int16_t pack_v0(float v) { return static_cast<int16_t>(std::lrint(v * V0_SCALE)); }
inline float unpack_v0(int16_t v) { return v / V0_SCALE; }

namespace search_detail {

// 経路の1歩: 節点は idx*2、辺は idx*2+1。
inline int32_t node_step(int i) { return i * 2; }
inline int32_t edge_step(int i) { return i * 2 + 1; }

inline double normal(Rng& rng) {
  const double u1 = 1.0 - uniform01(rng), u2 = uniform01(rng);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// ガンマ分布（形 a、尺度 1）。Marsaglia–Tsang。a < 1 は a+1 から作る。
inline double gamma(Rng& rng, double a) {
  if (a < 1.0) return gamma(rng, a + 1.0) * std::pow(1.0 - uniform01(rng), 1.0 / a);
  const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
  for (;;) {
    double x, v;
    do {
      x = normal(rng);
      v = 1.0 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const double u = 1.0 - uniform01(rng);
    if (u < 1.0 - 0.0331 * x * x * x * x || std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v;
  }
}

// splitmix64 の混ぜ合わせ（状態を持たない）。
inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// 引きの共通乱数（docs/SEARCH.md §2 の 3）: 鍵・深さ d・その辺の標本の番号 j・用途から [0, total) の値。
// 上位32bit × total で写すので、total が少し違っても同じ u はほぼ同じ位置に当たる。
inline uint32_t common_draw(uint64_t key, int d, int j, int purpose, uint32_t total) {
  const uint64_t u = mix64(key ^ mix64(static_cast<uint64_t>(d) << 34 | static_cast<uint64_t>(j) << 2 | purpose));
  return static_cast<uint32_t>(((u >> 32) * total) >> 32);
}

// 終局の値（その局面の手番側から見た値）。
inline float terminal_value(const State& s) {
  const int me = s.player, a = s.score[me], b = s.score[me ^ 1];
  return a > b ? 1.0f : a < b ? -1.0f : 0.0f;
}

// 山札の残り1枚の「置いた直後」の局面 s の厳密値（s の手番＝最後の1枚を引く側から見た値。docs/SEARCH.md §2「研究枠」）。
// 残りの1枚は必ず置ける（置けなければ apply が終局にしている）。引いて全合法手を置き、終局の値の最大。
inline float last_tile_value(const State& s) {
  uint8_t types[NUM_TYPES], weights[NUM_TYPES];
  chance_outcomes(s, types, weights);
  State d = s;
  draw(d, types[0]);
  uint32_t moves[MAX_MOVES];
  const int n = gen_moves(d, moves);
  float best = -1;
  for (int i = 0; i < n; ++i) {
    State x = d;
    apply(x, moves[i]);
    const float v = terminal_value(x);
    best = std::max(best, x.player == d.player ? v : -v);
  }
  return best;
}

}  // namespace search_detail

// 評価を待つ葉。
struct Leaf {
  State state;
  int32_t target;      // 葉の節点か辺（経路の1歩の形）
  int32_t path_begin;  // slot の path の中の経路
  int32_t path_len;
  uint8_t sym;
};

// 1局ぶんの木と作業領域。set_root のたびに空にして使い回す（容量は残す）。
struct SearchSlot {
  State root;
  std::vector<Node> nodes;
  std::vector<Edge> edges;
  std::vector<int32_t> path;  // 葉ごとの経路をつないだもの
  std::vector<Leaf> leaves;
  std::vector<float> root_priors;  // 雑音を足す前
  std::vector<int32_t> legal;      // 符号化の作業領域
  Rng rng, sym_rng;
  uint64_t draw_key = 0;   // 引きの共通乱数の鍵
  uint8_t search_sym = 0;  // SymMode::SEARCH のときの、この探索の sym
  int simulations = 0, started = 0, done = 0;
  float raw_value = 0;
  bool searching = false, noise = false;

  void set_root(const State& s, int sims, bool with_noise, uint64_t seed) {
    root = s;
    nodes.clear();
    edges.clear();
    path.clear();
    leaves.clear();
    root_priors.clear();
    rng = Rng(seed);
    sym_rng = Rng(Rng(seed ^ 0xD1B54A32D192ED03ull).next());
    search_sym = static_cast<uint8_t>(sym_rng.below(NUM_SYMS));
    draw_key = Rng(seed ^ 0x8CB92BA72F3D8DD7ull).next();
    simulations = sims;
    started = done = 0;
    raw_value = 0;
    searching = true;
    noise = with_noise;
    add_node(root, 0, 0, 0);
  }

  bool root_evaluated() const { return !nodes.empty() && nodes[0].n > 0; }

  // 決定節点を足し、合法手の辺を作る（事前確率は apply で入れる）。評価待ちにする。
  int add_node(const State& s, int type, int weight, int total) {
    uint32_t moves[MAX_MOVES];
    const int n = gen_moves(s, moves);
    const int id = static_cast<int>(nodes.size());
    nodes.push_back(Node{static_cast<int32_t>(edges.size()), 0, 0.0f, -1, static_cast<uint16_t>(n), 0,
                         static_cast<uint8_t>(type), 1, static_cast<uint8_t>(weight), static_cast<uint8_t>(total)});
    for (int i = 0; i < n; ++i) edges.push_back(Edge{moves[i], 0, 0, 0.0f, 0.0f, 0, -1, 0, 0});
    return id;
  }

  // 辺（確率節点）の値 q_e = Σ_c P_c · V_c + (1 − Σ_c P_c) · v0_e（評価済みの子だけ。docs/SEARCH.md §2 の 4）。
  double prob_value(const Edge& e) const {
    double ps = 0, vs = 0;
    for (int c = e.child; c >= 0; c = nodes[c].sibling) {
      const Node& d = nodes[c];
      if (!d.n) continue;
      const double p = static_cast<double>(d.weight) / d.total;
      ps += p;
      vs += p * d.w / d.n;
    }
    return vs + (1.0 - ps) * unpack_v0(e.v0);
  }

  // 辺の葉（置いた直後の局面 s）を網なしで決められるなら、その値（s の手番から見た値）を v に入れて真を返す。
  // 終局と、exact_leaf のときの山札の残り1枚（docs/SEARCH.md §2「研究枠」）。
  static bool exact_edge(const State& s, const SearchConfig& cfg, float& v) {
    using namespace search_detail;
    if (s.phase == OVER) {
      v = terminal_value(s);
      return true;
    }
    if (cfg.exact_leaf && s.n_remaining == 1) {
      v = last_tile_value(s);
      return true;
    }
    return false;
  }

  // 研究枠の引きの選び方（docs/SEARCH.md §2「研究枠」）。候補は widen なら chance_outcomes の全種類、でなければ既存の子の
  // 種類。得点が最大の種類（同点は番号の小さい方）の types の添字を返す。
  int choose_draw(const Edge& e, const uint8_t* types, const uint8_t* weights, int k, uint32_t total, bool widen,
                  const SearchConfig& cfg) const {
    int child_of[NUM_TYPES];
    std::fill(child_of, child_of + NUM_TYPES, -1);
    for (int c = e.child; c >= 0; c = nodes[c].sibling) child_of[nodes[c].type] = c;
    const bool impact = cfg.draw_select == DrawSelect::IMPACT;
    const double v0 = unpack_v0(e.v0);  // V_c と同じく置いた直後の手番から見た値
    double delta_bar = 0;               // 評価済みの子の |V_c − v0| の P_c 重み付き平均
    if (impact) {
      double ps = 0, ds = 0;
      for (int c = e.child; c >= 0; c = nodes[c].sibling) {
        const Node& d = nodes[c];
        if (!d.n) continue;
        const double p = static_cast<double>(d.weight) / d.total;
        ps += p;
        ds += p * std::fabs(static_cast<double>(d.w) / d.n - v0);
      }
      if (ps > 0) delta_bar = ds / ps;
    }
    int best = -1;
    double best_s = -1;
    for (int i = 0; i < k; ++i) {
      const int c = child_of[types[i]];
      if (c < 0 && !widen) continue;
      double n = 0, delta = delta_bar;
      if (c >= 0) {
        const Node& d = nodes[c];
        n = d.n + d.vl;
        if (d.n) delta = std::fabs(static_cast<double>(d.w) / d.n - v0);
      }
      double score = static_cast<double>(weights[i]) / total / (1 + n);
      if (impact) score *= cfg.draw_impact_eps + delta;
      if (score > best_s) {
        best_s = score;
        best = i;
      }
    }
    return best;
  }

  // PUCT（docs/SEARCH.md §2 の 1）。virtual loss は訪問数に足し、Q には vl_penalty の罰として入れる。
  int select(int node, const SearchConfig& cfg) const {
    const Node& d = nodes[node];
    const double sq = std::sqrt(static_cast<double>(d.n + d.vl));
    const double fpu = static_cast<double>(d.w) / d.n - cfg.fpu_reduction;
    int best = d.first_edge;
    double best_u = -1e300;
    for (int i = d.first_edge, end = d.first_edge + d.n_edges; i < end; ++i) {
      const Edge& e = edges[i];
      const int ne = e.n + e.vl;
      const double q = e.n ? -static_cast<double>(e.w) / e.n - cfg.vl_penalty * e.vl / ne
                       : e.vl ? -1.0  // 未訪問で評価待ち
                              : fpu;
      const double u = q + cfg.c_puct * e.prior * sq / (1 + ne);
      if (u > best_u) {
        best_u = u;
        best = i;
      }
    }
    return best;
  }

  // 経路 path[begin, end) に値 v（末尾の手番から見た値）を戻す（docs/SEARCH.md §2 の 4）。delta は次の段の W に足す値で、
  // 辺から親の節点へ上がるときに符号を反転する。辺は2回目の訪問から W = N · q_e を計算し直し、その差を親へ渡す。
  void backup(size_t begin, size_t end, float v, bool remove_vl) {
    float delta = v;
    for (size_t k = end; k-- > begin;) {
      const int32_t st = path[k];
      if (st & 1) {
        Edge& e = edges[st >> 1];
        e.n += 1;
        if (e.n == 1) {  // 最初の評価（葉はこの辺）
          e.v0 = pack_v0(v);
          e.w += delta;
        } else {
          const float w = static_cast<float>(e.n * prob_value(e));
          delta = w - e.w;
          e.w = w;
        }
        e.vl -= remove_vl;
        delta = -delta;
      } else {
        Node& d = nodes[st >> 1];
        d.n += 1;
        d.w += delta;
        d.vl -= remove_vl;
      }
    }
  }

  void add_leaf(const State& s, int32_t target, size_t begin, const SearchConfig& cfg) {
    for (size_t k = begin; k < path.size(); ++k) {
      const int32_t st = path[k];
      if (st & 1)
        ++edges[st >> 1].vl;
      else
        ++nodes[st >> 1].vl;
    }
    const uint8_t sym = cfg.sym_mode == SymMode::LEAF     ? static_cast<uint8_t>(sym_rng.below(NUM_SYMS))
                        : cfg.sym_mode == SymMode::SEARCH ? search_sym
                                                          : 0;
    leaves.push_back(Leaf{s, target, static_cast<int32_t>(begin), static_cast<int32_t>(path.size() - begin), sym});
  }

  // 根の全展開（docs/SEARCH.md §2）: 根の全合法手の「置いた直後」を葉にする（終局する手はその場で戻す）。
  // leaf_batch を超えてよく、合法手の数が simulations を超えるときは simulations をそこまで増やす。
  void expand_root(const SearchConfig& cfg) {
    using namespace search_detail;
    const int first = nodes[0].first_edge, n = nodes[0].n_edges;
    simulations = std::max(simulations, n);
    for (int e = first; e < first + n; ++e) {
      State s = root;
      apply(s, edges[e].move);
      const size_t begin = path.size();
      path.push_back(node_step(0));
      path.push_back(edge_step(e));
      ++started;
      float v;
      if (exact_edge(s, cfg, v)) {
        edges[e].flags |= EDGE_TERMINAL;
        backup(begin, path.size(), v, false);
        path.resize(begin);
        ++done;
      } else {
        edges[e].flags |= EDGE_PENDING;
        add_leaf(s, edge_step(e), begin, cfg);
      }
    }
  }

  // 葉を集める（docs/SEARCH.md §2・§3）。
  void collect(const SearchConfig& cfg) {
    using namespace search_detail;
    leaves.clear();
    path.clear();
    if (!searching) return;
    if (!root_evaluated()) {
      path.push_back(node_step(0));
      add_leaf(root, node_step(0), 0, cfg);
      return;
    }
    if (cfg.root_expand_all && started == 0) {
      expand_root(cfg);
      return;
    }
    while (static_cast<int>(leaves.size()) < cfg.leaf_batch && started < simulations) {
      State s = root;
      const size_t begin = path.size();
      int node = 0, depth = 0;  // depth: ここまでに通った引きの数
      path.push_back(node_step(0));
      for (;;) {
        const int e = select(node, cfg);
        path.push_back(edge_step(e));
        apply(s, edges[e].move);
        // 終局の辺（exact_leaf の厳密値の辺を含む）。値は初回だけ使い、以後は v0 から計算し直す
        float v = unpack_v0(edges[e].v0);
        if ((edges[e].flags & EDGE_TERMINAL) ||
            (edges[e].n == 0 && !(edges[e].flags & EDGE_PENDING) && exact_edge(s, cfg, v))) {
          edges[e].flags |= EDGE_TERMINAL;
          backup(begin, path.size(), v, false);
          path.resize(begin);
          ++started;
          ++done;
          break;
        }
        if (edges[e].flags & EDGE_PENDING) {  // 評価待ちに当たった
          path.resize(begin);
          return;
        }
        if (edges[e].n == 0) {
          edges[e].flags |= EDGE_PENDING;
          add_leaf(s, edge_step(e), begin, cfg);
          ++started;
          break;
        }
        // 引き（progressive widening）
        uint8_t types[NUM_TYPES], weights[NUM_TYPES];
        const int k = chance_outcomes(s, types, weights);
        uint32_t total = 0;
        for (int i = 0; i < k; ++i) total += weights[i];
        auto widen = [&] {  // 子の数が progressive widening の上限未満
          const int limit = static_cast<int>(std::ceil(cfg.pw_c * std::pow(static_cast<double>(edges[e].n), cfg.pw_alpha)));
          return static_cast<int>(edges[e].n_children) < limit;
        };
        int t = 0;
        if (cfg.draw_select == DrawSelect::SAMPLE) {
          const int j = edges[e].n - 1 + edges[e].vl;  // この辺の標本の番号
          uint32_t r = common_draw(draw_key, depth, j, 0, total);  // 引きの共通乱数（docs/SEARCH.md §2 の 3）
          while (r >= weights[t]) r -= weights[t++];
        } else {
          t = choose_draw(edges[e], types, weights, k, total, widen(), cfg);
        }
        const int type = types[t];
        int c = edges[e].child;
        while (c >= 0 && nodes[c].type != type) c = nodes[c].sibling;
        if (c < 0) {
          if (widen()) {
            draw(s, type);
            c = add_node(s, type, weights[t], total);
            nodes[c].sibling = edges[e].child;
            edges[e].child = c;
            ++edges[e].n_children;
            path.push_back(node_step(c));
            add_leaf(s, node_step(c), begin, cfg);
            ++started;
            break;
          }
          // 上限: 既存の子から確率に比例して選び直す。兄弟の辺で順が揃うよう、種類の昇順に見る
          int of_type[NUM_TYPES];
          uint32_t w[NUM_TYPES] = {}, sum = 0;
          for (int x = edges[e].child; x >= 0; x = nodes[x].sibling) {
            of_type[nodes[x].type] = x;
            sum += w[nodes[x].type] = s.remaining[nodes[x].type];
          }
          uint32_t r = common_draw(draw_key, depth, edges[e].n - 1 + edges[e].vl, 1, sum);
          int u = 0;
          while (r >= w[u]) r -= w[u++];
          c = of_type[u];
        }
        if (nodes[c].pending) {
          path.resize(begin);
          return;
        }
        draw(s, nodes[c].type);
        node = c;
        ++depth;
        path.push_back(node_step(c));
      }
    }
  }

  // 葉 i に評価を入れて逆戻しする。priors はその葉の合法手の分（決定節点の葉だけ）。
  void apply_leaf(int i, const float* priors, float value, const SearchConfig& cfg) {
    const Leaf& leaf = leaves[i];
    if (leaf.target & 1) {
      edges[leaf.target >> 1].flags &= ~EDGE_PENDING;
    } else {
      const int id = leaf.target >> 1;
      Node& d = nodes[id];
      d.pending = 0;
      Edge* e = edges.data() + d.first_edge;
      for (int k = 0; k < d.n_edges; ++k) e[k].prior = priors[k];
      if (id == 0) {
        raw_value = value;
        root_priors.assign(priors, priors + d.n_edges);
        if (noise) {
          const double alpha = cfg.dirichlet_total_alpha / d.n_edges, eps = cfg.dirichlet_epsilon;
          std::vector<double> eta(d.n_edges);
          double sum = 0;
          for (auto& x : eta) sum += x = search_detail::gamma(rng, alpha);
          for (int k = 0; k < d.n_edges; ++k)
            e[k].prior = static_cast<float>((1 - eps) * priors[k] + eps * (sum > 0 ? eta[k] / sum : 1.0 / d.n_edges));
        }
      } else {
        ++done;
      }
    }
    if (leaf.target & 1) ++done;
    backup(leaf.path_begin, leaf.path_begin + leaf.path_len, value, true);
  }

  // 検証用: 不変条件（docs/SEARCH.md §4）。崩れていれば理由を返す。
  std::string check() const {
    if (!searching && nodes.empty()) return {};
    if (!leaves.empty()) return "評価待ちの葉がある";
    for (size_t i = 0; i < nodes.size(); ++i) {
      const Node& d = nodes[i];
      if (d.vl || d.pending) return "節点に virtual loss か評価待ちが残っている";
      if (!(std::fabs(d.w) <= d.n + 1e-3f)) return "節点の価値が [-1, 1] の外";
      int64_t sum = 0;
      for (int k = 0; k < d.n_edges; ++k) sum += edges[d.first_edge + k].n;
      if (d.n > 0 && d.n != sum + 1) return "節点の訪問数 != 辺の訪問数の合計 + 1";
      if (d.n == 0 && (i != 0 || sum)) return "評価されていない節点";
      double own = d.w;  // W_D − Σ_e W_D の辺の分 = v_D
      for (int k = 0; k < d.n_edges; ++k) own += edges[d.first_edge + k].w;
      if (d.n > 0 && !(std::fabs(own) <= 1 + 1e-4 * d.n)) return "節点の W − 辺の W の合計が [-1, 1] の外";
    }
    for (const Edge& e : edges) {
      if (e.vl || (e.flags & EDGE_PENDING)) return "辺に virtual loss か評価待ちが残っている";
      if (!(std::fabs(e.w) <= e.n + 1e-3f)) return "辺の価値が [-1, 1] の外";
      int64_t sum = 0;
      int count = 0;
      for (int c = e.child; c >= 0; c = nodes[c].sibling, ++count) sum += nodes[c].n;
      if (count != e.n_children) return "子の数が合わない";
      if (e.flags & EDGE_TERMINAL) {
        if (count) return "終局の辺に子がある";
      } else if (e.n > 0 && e.n != sum + 1) {
        return "辺の訪問数 != 子の訪問数の合計 + 1";
      }
      if (e.n > 0 && !(std::fabs(e.w / e.n - prob_value(e)) <= 1e-4))
        return "辺の値が確率の重み付けの式に合わない";
    }
    if (root_evaluated()) {
      int64_t sum = 0;
      for (int k = 0; k < nodes[0].n_edges; ++k) sum += edges[nodes[0].first_edge + k].n;
      if (sum != done) return "根の訪問数の合計 != 探索数";
    }
    return {};
  }
};

// 多数の slot。collect（葉を集める）→ encode（符号化）→ apply（逆戻し）の順に呼ぶ。
// 各段は slot をスレッドに分ける（slot は自分の領域だけを触る）。
class SearchSession {
 public:
  explicit SearchSession(const SearchConfig& cfg) : cfg_(cfg), slots_(cfg.slots), leaf_begin_(cfg.slots + 1, 0) {}

  int num_slots() const { return static_cast<int>(slots_.size()); }
  const SearchSlot& slot(int i) const { return slots_[i]; }

  void set_root(int slot, const State& s, int simulations, bool noise, uint64_t seed) {
    slots_[slot].set_root(s, simulations, noise, seed);
  }

  bool all_done() const {
    for (const auto& s : slots_)
      if (s.searching) return false;
    return true;
  }

  // 葉を集め、葉の総数を返す。葉 i は slot の昇順、slot の中は集めた順。
  int collect() {
    parallel([&](int i) { slots_[i].collect(cfg_); });
    leaf_begin_[0] = 0;
    for (int i = 0; i < num_slots(); ++i) leaf_begin_[i + 1] = leaf_begin_[i] + static_cast<int>(slots_[i].leaves.size());
    return leaf_begin_.back();
  }

  // 葉の局面の最大トークン数を token_multiple の倍数へ切り上げたもの（葉がなければ token_multiple）。
  int tokens_needed() const {
    int n = 1;
    for (const auto& s : slots_)
      for (const auto& l : s.leaves) n = std::max(n, l.state.n_frontier + l.state.n_tiles);
    const int m = cfg_.token_multiple;
    return (n + m - 1) / m * m;
  }

  // 合法手の範囲（B+1）。決定節点の葉だけが合法手を持つ。
  void legal_offsets(int64_t* out) const {
    int64_t k = 0;
    out[0] = 0;
    for (const auto& s : slots_)
      for (const auto& l : s.leaves) {
        k += (l.target & 1) ? 0 : s.nodes[l.target >> 1].n_edges;
        *++out = k;
      }
  }

  // 葉を符号化する。row(i) は葉 i の出力先（詰め物で初期化済み）を返す（スレッドから呼ぶ）。
  template <class RowFn>
  void encode(int T, RowFn row, const int64_t* offsets, int32_t* legal_ids, uint8_t* phase, uint8_t* sym,
              int32_t* slot_of) {
    parallel([&](int si) {
      SearchSlot& s = slots_[si];
      for (size_t j = 0; j < s.leaves.size(); ++j) {
        const int i = leaf_begin_[si] + static_cast<int>(j);
        const Leaf& l = s.leaves[j];
        s.legal.clear();
        encode_state(l.state, l.sym, T, row(i), s.legal);  // T は tokens_needed 以上、葉は終局でない
        std::copy(s.legal.begin(), s.legal.end(), legal_ids + offsets[i]);
        phase[i] = l.state.phase;
        sym[i] = l.sym;
        slot_of[i] = si;
      }
    });
  }

  // 評価を入れて逆戻しし、探索を終えた slot を返す。priors は legal_offsets の並び、values は葉ごと。
  std::vector<int32_t> apply(const float* priors, const int64_t* offsets, const float* values) {
    std::vector<uint8_t> finished(slots_.size(), 0);
    parallel([&](int si) {
      SearchSlot& s = slots_[si];
      for (size_t j = 0; j < s.leaves.size(); ++j) {
        const int i = leaf_begin_[si] + static_cast<int>(j);
        s.apply_leaf(static_cast<int>(j), priors + offsets[i], values[i], cfg_);
      }
      s.leaves.clear();
      s.path.clear();
      if (s.searching && s.root_evaluated() && s.done == s.simulations) {
        s.searching = false;
        finished[si] = 1;
      }
    });
    std::fill(leaf_begin_.begin(), leaf_begin_.end(), 0);
    std::vector<int32_t> out;
    for (int i = 0; i < num_slots(); ++i)
      if (finished[i]) out.push_back(i);
    return out;
  }

 private:
  template <class F>
  void parallel(F fn) {
    const int n = num_slots();
    const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const int workers = std::min(n, cfg_.threads > 0 ? cfg_.threads : hw);
    if (workers <= 1) {
      for (int i = 0; i < n; ++i) fn(i);
      return;
    }
    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w)
      pool.emplace_back([&, w] {
        for (int i = n * w / workers, end = n * (w + 1) / workers; i < end; ++i) fn(i);
      });
    for (auto& t : pool) t.join();
  }

  SearchConfig cfg_;
  std::vector<SearchSlot> slots_;
  std::vector<int> leaf_begin_;
};

}  // namespace ccarcassonne
