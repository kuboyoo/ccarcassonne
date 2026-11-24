// 乱択の対局で不変条件を確かめる（docs/DESIGN.md §6-5）。ASan/UBSan でも回す。
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ccarcassonne/engine.h"

using namespace ccarcassonne;

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed (game %d)\n", __FILE__, __LINE__, #cond, g_game); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

static int g_game = 0;
static int16_t grid[65536];  // セル -> タイル番号（-1 は空き）

static void check(const State& s, int discarded) {
  // 72枚の保存
  int rem = 0;
  for (int t = 0; t < NUM_TYPES; ++t) rem += s.remaining[t];
  CHECK(rem == s.n_remaining);
  CHECK(s.n_tiles + s.n_remaining + (s.phase == AWAIT_MOVE) + discarded == TOTAL_TILES);
  int placed[NUM_TYPES] = {};
  for (int t = 0; t < s.n_tiles; ++t) ++placed[s.tile_type[t]];
  for (int t = 0; t < NUM_TYPES; ++t)
    CHECK(placed[t] + s.remaining[t] + (s.phase == AWAIT_MOVE && s.cur_type == t) <= TYPE_COUNT[t]);

  // 盤
  for (int t = 0; t < s.n_tiles; ++t) grid[s.tile_cell[t]] = static_cast<int16_t>(t);

  // comp / next / size / open / meep の整合
  CHECK(s.n_tiles == 0 || s.tile_base[s.n_tiles - 1] + NUM_PIECES[s.tile_type[s.n_tiles - 1]][s.tile_rot[s.n_tiles - 1]] == s.n_nodes);
  int total = 0;
  for (int x = 0; x < s.n_nodes; ++x) {
    int r = s.comp[x];
    CHECK(r < s.n_nodes && s.comp[r] == r);
    CHECK(s.tile_base[s.node_tile[x]] <= x);
    if (r != x) continue;
    int n = 0, open = 0, kind = -1;
    int y = r;
    do {
      CHECK(s.comp[y] == r);
      int t = s.node_tile[y], ty = s.tile_type[t], ro = s.tile_rot[t], p = y - s.tile_base[t];
      int k = KIND[ty][ro][p];
      CHECK(kind < 0 || kind == k);
      kind = k;
      for (int side = 0; side < 4; ++side)
        if (SIDE_MASK[ty][ro][p] >> side & 1) open += grid[(s.tile_cell[t] + detail::DCELL[side]) & 0xFFFF] < 0;
      ++n;
      CHECK(n <= s.n_nodes);
      y = s.next[y];
    } while (y != r);
    CHECK(n == s.size[r]);
    CHECK(open == s.open[r]);
    total += n;
    int cnt[2] = {0, 0};
    for (int p = 0; p < 2; ++p)
      for (uint16_t m : s.meeple_node[p])
        if (m != NO_NODE && s.comp[m] == r) ++cnt[p];
    CHECK(cnt[0] == s.meep[r][0] && cnt[1] == s.meep[r][1]);
    if (s.phase != OVER && kind <= ROAD && s.open[r] == 0) CHECK(cnt[0] + cnt[1] == 0);  // 完成した地物は空
  }
  CHECK(total == s.n_nodes);

  // ミープルの保存
  for (int p = 0; p < 2; ++p) {
    int on = 0;
    for (uint16_t m : s.meeple_node[p]) on += m != NO_NODE;
    CHECK(s.supply[p] + on == MEEPLES);
    if (s.phase == OVER) CHECK(on == 0);
  }

  // frontier: タイルに辺で隣接する空きマスと一致し、要求と隣のタイル番号が正しい
  int expect = 0;
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) {
      uint16_t c = static_cast<uint16_t>(s.tile_cell[t] + detail::DCELL[side]);
      if (grid[c] >= 0) continue;
      grid[c] = -2;  // 数えた印
    }
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) {
      uint16_t c = static_cast<uint16_t>(s.tile_cell[t] + detail::DCELL[side]);
      if (grid[c] == -2) {
        ++expect;
        grid[c] = -3;
      }
    }
  CHECK(expect == s.n_frontier);
  for (int i = 0; i < s.n_frontier; ++i) {
    uint16_t c = s.f_cell[i];
    CHECK(grid[c] == -3);
    grid[c] = -4;  // 重複の検出
    uint8_t req = 0;
    for (int side = 0; side < 4; ++side) {
      int u = grid[(c + detail::DCELL[side]) & 0xFFFF];
      if (u < 0) u = NO_TILE;
      CHECK(s.f_nb[i][side] == u);
      if (u != NO_TILE) req |= ((EDGES[s.tile_type[u]][s.tile_rot[u]] >> (2 * ((side + 2) & 3))) & 3) << (2 * side);
    }
    CHECK(s.f_req[i] == req);
  }

  // 修道院
  int mons = 0;
  for (int t = 0; t < s.n_tiles; ++t) mons += MONASTERY_PIECE[s.tile_type[t]][s.tile_rot[t]] >= 0;
  CHECK(mons == s.n_mon);
  for (int i = 0; i < s.n_mon; ++i) {
    int cnt = 0;
    for (int t = 0; t < s.n_tiles; ++t) cnt += detail::adjacent8(s.tile_cell[t], s.tile_cell[s.mon_tile[i]]);
    CHECK(cnt == s.mon_cnt[i]);
  }

  // 合法手: すべて is_legal、重複なし
  if (s.phase == AWAIT_MOVE) {
    static uint32_t buf[MAX_MOVES];
    int n = gen_moves(s, buf);
    CHECK(n > 0);
    for (int i = 0; i < n; ++i) {
      CHECK(is_legal(s, buf[i]));
      CHECK(i == 0 || buf[i] != buf[i - 1]);
    }
  }

  // 盤を消す
  for (int t = 0; t < s.n_tiles; ++t)
    for (int side = 0; side < 4; ++side) grid[(s.tile_cell[t] + detail::DCELL[side]) & 0xFFFF] = -1;
  for (int t = 0; t < s.n_tiles; ++t) grid[s.tile_cell[t]] = -1;
}

int main(int argc, char** argv) {
  int games = argc > 1 ? std::atoi(argv[1]) : 10000;
  for (auto& v : grid) v = -1;
  Rng rng(20261124);
  long moves = 0;
  for (g_game = 0; g_game < games; ++g_game) {
    State s;
    init(s);
    int discarded = 0;
    check(s, discarded);
    while (s.phase != OVER) {
      int before = s.n_remaining;
      draw_random(s, rng);
      discarded += before - 1 - s.n_remaining;
      check(s, discarded);
      before = s.n_remaining;
      apply(s, random_move(s, rng));
      discarded += before - s.n_remaining;
      ++moves;
      check(s, discarded);
    }
    CHECK(s.n_tiles + discarded == TOTAL_TILES);
  }
  std::printf("selfcheck ok: %d games, %ld moves\n", games, moves);
  return 0;
}
