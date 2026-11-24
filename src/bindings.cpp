// 最小の Python binding（docs/DESIGN.md §5 の「Python binding（M1 の最小）」）。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstring>
#include <string>
#include <tuple>

#include "ccarcassonne/engine.h"

namespace py = pybind11;
using namespace ccarcassonne;

namespace {

struct Game {
  State s;
  Game() { init(s); }

  void need(bool ok, const char* msg) const {
    if (!ok) throw py::value_error(msg);
  }
  void check_type(int type) const { need(type >= 0 && type < NUM_TYPES, "種類の番号が範囲外"); }
};

template <class T, size_t N>
py::tuple to_tuple(const T (&a)[N]) {
  py::tuple t(N);
  for (size_t i = 0; i < N; ++i) t[i] = static_cast<int>(a[i]);
  return t;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "ccarcassonne のコア";
  m.attr("AWAIT_DRAW") = static_cast<int>(AWAIT_DRAW);
  m.attr("AWAIT_MOVE") = static_cast<int>(AWAIT_MOVE);
  m.attr("OVER") = static_cast<int>(OVER);
  m.attr("NUM_TYPES") = NUM_TYPES;
  m.attr("START_TYPE") = START_TYPE;

  m.def("pack_move", [](int x, int y, int rot, int slot) { return pack_move(x, y, rot, slot); });
  m.def("unpack_move", [](uint32_t mv) {
    return std::make_tuple(cell_x(move_cell(mv)), cell_y(move_cell(mv)), move_rot(mv), move_slot(mv));
  });

  py::class_<Rng>(m, "Rng")
      .def(py::init<uint64_t>(), py::arg("seed"))
      .def("below", [](Rng& r, uint32_t n) {
        if (n == 0) throw py::value_error("n は1以上");
        return r.below(n);
      });

  py::class_<Game>(m, "Game")
      .def(py::init<>())
      .def("copy", [](const Game& g) { return g; })
      .def("snapshot", [](const Game& g) { return py::bytes(reinterpret_cast<const char*>(&g.s), sizeof(State)); })
      .def_static("from_snapshot",
                  [](py::bytes b) {
                    std::string_view v = b;
                    if (v.size() != sizeof(State)) throw py::value_error("スナップショットの長さが違う");
                    Game g;
                    std::memcpy(&g.s, v.data(), sizeof(State));
                    return g;
                  })
      .def_property_readonly("phase", [](const Game& g) { return static_cast<int>(g.s.phase); })
      .def_property_readonly("player", [](const Game& g) { return static_cast<int>(g.s.player); })
      .def_property_readonly("cur_type", [](const Game& g) { return static_cast<int>(g.s.cur_type); })
      .def_property_readonly("scores", [](const Game& g) { return to_tuple(g.s.score); })
      .def_property_readonly("supply", [](const Game& g) { return to_tuple(g.s.supply); })
      .def_property_readonly("remaining", [](const Game& g) { return to_tuple(g.s.remaining); })
      .def("tiles",
           [](const Game& g) {
             py::array_t<int32_t> a({static_cast<py::ssize_t>(g.s.n_tiles), py::ssize_t{4}});
             auto r = a.mutable_unchecked<2>();
             for (int t = 0; t < g.s.n_tiles; ++t) {
               r(t, 0) = cell_x(g.s.tile_cell[t]);
               r(t, 1) = cell_y(g.s.tile_cell[t]);
               r(t, 2) = g.s.tile_type[t];
               r(t, 3) = g.s.tile_rot[t];
             }
             return a;
           })
      .def("meeples",
           [](const Game& g) {
             py::ssize_t on = 0;
             for (const auto& row : g.s.meeple_node)
               for (uint16_t node : row) on += node != NO_NODE;
             py::array_t<int32_t> a({on, py::ssize_t{4}});
             auto r = a.mutable_unchecked<2>();
             py::ssize_t n = 0;
             for (int p = 0; p < 2; ++p)
               for (uint16_t node : g.s.meeple_node[p]) {
                 if (node == NO_NODE) continue;
                 int t = g.s.node_tile[node], type = g.s.tile_type[t], rot = g.s.tile_rot[t];
                 r(n, 0) = p;
                 r(n, 1) = cell_x(g.s.tile_cell[t]);
                 r(n, 2) = cell_y(g.s.tile_cell[t]);
                 r(n, 3) = SLOT[type][rot][node - g.s.tile_base[t]];
                 ++n;
               }
             return a;
           })
      .def("placeable_mask", [](const Game& g) { return placeable_mask(g.s); })
      .def("draw",
           [](Game& g, int type) {
             g.check_type(type);
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             g.need(placeable_mask(g.s) >> type & 1, "残っていないか置けない種類");
             draw(g.s, type);
           })
      .def("discard",
           [](Game& g, int type) {
             g.check_type(type);
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             g.need(g.s.remaining[type] > 0, "残っていない種類");
             g.need(!(placeable_mask(g.s) >> type & 1), "置ける種類は捨てられない");
             discard(g.s, type);
           })
      .def("draw_random",
           [](Game& g, Rng& rng) {
             g.need(g.s.phase == AWAIT_DRAW, "引く局面ではない");
             return draw_random(g.s, rng);
           })
      .def("chance_outcomes",
           [](const Game& g) {
             uint8_t types[NUM_TYPES], weights[NUM_TYPES];
             int n = chance_outcomes(g.s, types, weights);
             return std::make_pair(py::array_t<uint8_t>(n, types), py::array_t<uint8_t>(n, weights));
           })
      .def("legal_moves",
           [](const Game& g) {
             std::array<uint32_t, MAX_MOVES> buf;
             int n = gen_moves(g.s, buf.data());
             return py::array_t<uint32_t>(n, buf.data());
           })
      .def("is_legal", [](const Game& g, uint32_t mv) { return is_legal(g.s, mv); })
      .def("apply",
           [](Game& g, uint32_t mv) {
             g.need(is_legal(g.s, mv), "不正な手");
             apply(g.s, mv);
           })
      .def("apply_trusted", [](Game& g, uint32_t mv) { apply(g.s, mv); })
      .def("projected_scores", [](const Game& g) {
        int out[2];
        projected_scores(g.s, out);
        return std::make_tuple(out[0], out[1]);
      });
}
