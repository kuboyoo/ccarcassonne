"""テスト側の独立実装（DESIGN §6-4・§6-7）。

エンジンの表（FIT・SLOT など）や frontier を使わず、data/tiles.json からタイルを自前で回し、盤全体の地物を
自前の Union-Find で求める。合法手の網羅（test_exhaustive）と観測・補助の教師（test_observation ほか）が使う。
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import ccarcassonne as cc

ROOT = Path(__file__).resolve().parents[1]
RAW = json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]
CITY, ROAD, FIELD, MONASTERY = 1, 2, 3, 4
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))
NEIGHBORS8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def rotate(raw: dict, r: int) -> frozenset:
    """r 回まわしたタイルの断片の集合。断片は (kind, 辺, 半辺, 盾, 接する都市の辺の集合)。"""

    def rs(s):
        return (s + r) % 4

    def rh(h):
        return rs(h // 2) * 2 + h % 2

    cities = [frozenset(rs(s) for s in c["sides"]) for c in raw["cities"]]
    pieces = [(CITY, cities[i], frozenset(), c["pennant"], frozenset()) for i, c in enumerate(raw["cities"])]
    pieces += [(ROAD, frozenset(rs(s) for s in road), frozenset(), False, frozenset()) for road in raw["roads"]]
    pieces += [
        (FIELD, frozenset(), frozenset(rh(h) for h in f["halves"]), False, frozenset(cities[c] for c in f["cities"]))
        for f in raw["fields"]
    ]
    if raw["monastery"]:
        pieces.append((MONASTERY, frozenset(), frozenset(), False, frozenset()))
    return frozenset(pieces)


def slot_of(piece) -> int:
    kind, sides, halves = piece[:3]
    if kind in (CITY, ROAD):
        return 1 + min(sides)
    if kind == FIELD:
        return 5 + min(halves)
    return 13


def edge(pieces, side: int) -> int:
    for p in pieces:
        if side in p[1]:
            return p[0]
    return FIELD


# ROT[type][r] = (断片の集合, 同じ形になる最小の回転)
ROT = []
for raw in RAW:
    shapes = [rotate(raw, r) for r in range(4)]
    ROT.append([(shapes[r], min(q for q in range(4) if shapes[q] == shapes[r])) for r in range(4)])


def joined(p, q, s: int) -> bool:
    """辺 s で隣り合うタイルの断片 p と q（q は隣のタイルの断片）がつながるか。"""
    os_ = (s + 2) % 4
    return (s in p[1] and os_ in q[1]) or any((s * 2 + h) in p[2] and (os_ * 2 + 1 - h) in q[2] for h in (0, 1))


def piece_at(pieces, slot: int):
    (p,) = [p for p in pieces if slot_of(p) == slot]
    return p


class Board:
    """置かれたタイル（x, y, type, rot の列）の盤全体の地物。断片は (x, y, piece)。"""

    def __init__(self, tiles):
        self.tiles = []
        self.board: dict = {}
        self.parent: dict = {}
        for x, y, t, r in tiles:
            self._put(x, y, t, r)

    def _put(self, x, y, t, r) -> None:
        """タイルを置き、断片を隣のタイルの断片とつなぐ。"""
        pieces = ROT[t][r][0]
        self.tiles.append((x, y, t, r))
        self.board[(x, y)] = pieces
        for p in pieces:
            self.parent[(x, y, p)] = (x, y, p)
        for s, (dx, dy) in enumerate(DIRS):
            for q in self.board.get((x + dx, y + dy)) or ():
                for p in pieces:
                    if joined(p, q, s):
                        self.parent[self.find((x, y, p))] = self.find((x + dx, y + dy, q))

    def with_tile(self, x, y, t, r) -> "Board":
        """タイル1枚を置いた後の盤（自分は変えない）。"""
        b = Board(())
        b.tiles = list(self.tiles)
        b.board = dict(self.board)
        b.parent = dict(self.parent)
        b._put(x, y, t, r)
        return b

    @functools.cached_property
    def members(self) -> dict:
        out: dict = {}
        for node in self.parent:
            out.setdefault(self.find(node), []).append(node)
        return out

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def open_edges(self, root) -> int:
        return sum(
            (x + DIRS[s][0], y + DIRS[s][1]) not in self.board for x, y, p in self.members[root] for s in p[1]
        )

    def tile_count(self, root) -> int:
        return len({(x, y) for x, y, _ in self.members[root]})

    def pennants(self, root) -> int:
        return sum(p[3] for _, _, p in self.members[root])

    def city_of(self, x, y, sides):
        (c,) = [p for p in self.board[(x, y)] if p[0] == CITY and p[1] == sides]
        return self.find((x, y, c))

    def adjacent_cities(self, root) -> set:
        return {self.city_of(x, y, sides) for x, y, p in self.members[root] for sides in p[4]}

    def filled_around(self, x, y) -> int:
        return sum((x + dx, y + dy) in self.board for dx, dy in NEIGHBORS8)

    def kind(self, root) -> int:
        return root[2][0]

    def end_points(self, root, complete: bool) -> int:
        """得点されるときの点（complete: 完成して得点されたか）。"""
        k = self.kind(root)
        if k == CITY:
            v = self.tile_count(root) + self.pennants(root)
            return 2 * v if complete else v
        if k == ROAD:
            return self.tile_count(root)
        if k == FIELD:
            return 3 * sum(self.open_edges(c) == 0 for c in self.adjacent_cities(root))
        x, y, _ = root
        return 1 + self.filled_around(x, y)

    def complete(self, root) -> bool:
        k = self.kind(root)
        if k in (CITY, ROAD):
            return self.open_edges(root) == 0
        if k == MONASTERY:
            return self.filled_around(*root[:2]) == 8
        return False

    def frontier(self) -> list:
        """タイルに辺で隣接する空きマス（セルの昇順）。"""
        cells = {(x + dx, y + dy) for x, y in self.board for dx, dy in DIRS} - set(self.board)
        return sorted(cells, key=lambda c: ((c[1] + 128) << 8) | (c[0] + 128))

    def fits(self, x, y, pieces) -> bool:
        for s, (dx, dy) in enumerate(DIRS):
            nb = self.board.get((x + dx, y + dy))
            if nb is not None and edge(nb, (s + 2) % 4) != edge(pieces, s):
                return False
        return True


# ---- 観測 v1（docs/OBSERVATION.md）を sym=0 で素朴に作る ------------------------------------------

TOKEN_FEATURES, GLOBAL_FEATURES, AUX_PLACES = 88, 60, 13


def _feature_slots(b: Board, x, y, pieces):
    """タイルの13個の欄（辺4・半辺8・修道院1）の地物の代表（なければ None）。pieces は自分の断片。"""
    out = [None] * AUX_PLACES
    for p in pieces:
        for s in p[1]:
            out[s] = b.find((x, y, p))
        for h in p[2]:
            out[4 + h] = b.find((x, y, p))
        if p[0] == MONASTERY:
            out[12] = b.find((x, y, p))
    return out


def _frontier_slots(b: Board, x, y):
    """frontier のマスの13個の欄: 隣のタイルがこのマスに向けている断片の地物。"""
    out = [None] * AUX_PLACES
    for s, (dx, dy) in enumerate(DIRS):
        nx, ny = x + dx, y + dy
        nb = b.board.get((nx, ny))
        if nb is None:
            continue
        os_ = (s + 2) % 4
        for q in nb:
            if os_ in q[1]:
                out[s] = b.find((nx, ny, q))
            for h in (0, 1):
                if os_ * 2 + 1 - h in q[2]:
                    out[4 + s * 2 + h] = b.find((nx, ny, q))
    return out


def observe(g: cc.Game) -> dict:
    """sym=0 の観測。tokens は (n, 88) のリスト、ほかも encode と同じ名前。slots は補助の教師の計算用。"""
    assert g.phase in (cc.AWAIT_DRAW, cc.AWAIT_MOVE)
    tiles = g.tiles().tolist()
    b = Board(tiles)
    me = g.player
    meep = {}  # 地物 -> [p0, p1]
    on_tile = {}
    for pl, x, y, slot in g.meeples().tolist():
        root = b.find((x, y, piece_at(b.board[(x, y)], slot)))
        meep.setdefault(root, [0, 0])[pl] += 1
        on_tile[(x, y)] = (pl, slot)

    def mine(root):
        m = meep.get(root, [0, 0])
        return m[me], m[1 - me]

    frontier = b.frontier()
    remaining = list(g.remaining)
    tokens, coords, slots, kinds = [], [], [], []
    for x, y in frontier:
        v = [0] * TOKEN_FEATURES
        v[1] = 1
        sl = _frontier_slots(b, x, y)
        for s, (dx, dy) in enumerate(DIRS):
            nb = b.board.get((x + dx, y + dy))
            v[2 + 4 * s + (0 if nb is None else edge(nb, (s + 2) % 4))] = 1
        _write_features(b, v, sl, mine)
        if g.phase == cc.AWAIT_MOVE:
            for r in range(4):
                pieces, canon = ROT[g.cur_type][r]
                v[82 + r] = int(canon == r and b.fits(x, y, pieces))
        fit = [t for t in range(len(RAW)) if remaining[t] and any(b.fits(x, y, ROT[t][r][0]) for r in range(4))]
        v[86] = sum(remaining[t] for t in fit)
        v[87] = len(fit)
        tokens.append(v)
        slots.append(sl)
        kinds.append(("frontier", x, y))
    for i, (x, y, t, r) in enumerate(tiles):
        pieces = ROT[t][r][0]
        v = [0] * TOKEN_FEATURES
        v[0] = 1
        for s in range(4):
            v[2 + 4 * s + edge(pieces, s)] = 1
        sl = _feature_slots(b, x, y, pieces)
        _write_features(b, v, sl, mine)
        if sl[12] is not None:
            v[74] = 1
            v[75] = b.filled_around(x, y)
            v[76], v[77] = mine(sl[12])
        v[78] = int(any(p[3] for p in pieces))
        if (x, y) in on_tile:
            v[79 + (on_tile[(x, y)][0] != me)] = 1
        v[81] = int(i == len(tiles) - 1)
        tokens.append(v)
        slots.append(sl)
        kinds.append(("tile", x, y))

    xs = [t[0] for t in tiles]
    ys = [t[1] for t in tiles]
    cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
    coords = [[x - cx, y - cy] for _, x, y in kinds]

    ids: dict = {}
    features = [[-1 if r is None else ids.setdefault(r, len(ids)) for r in sl] for sl in slots]

    gl = [0] * GLOBAL_FEATURES
    gl[0 if g.phase == cc.AWAIT_DRAW else 1] = 1
    if g.phase == cc.AWAIT_MOVE:
        gl[2 + g.cur_type] = 1
    for t in range(len(RAW)):
        gl[26 + t] = remaining[t]
    gl[50] = sum(remaining)
    k = sum(remaining) + (g.phase == cc.AWAIT_MOVE)
    gl[51], gl[52] = (k + 1) // 2, k // 2
    sc, pj, sp = list(g.scores), list(g.projected_scores()), list(g.supply)
    gl[53], gl[54] = min(sc[me], 255), min(sc[1 - me], 255)
    gl[55], gl[56] = min(pj[me], 255), min(pj[1 - me], 255)
    gl[57], gl[58] = sp[me], sp[1 - me]
    gl[59] = int(me == 0)

    index = {c: i for i, c in enumerate(frontier)}
    legal_ids = []
    for m in g.legal_moves().tolist():
        x, y, r, slot = cc.unpack_move(m)
        legal_ids.append(index[(x, y)] * 56 + r * 14 + slot)
    return {
        "tokens": tokens,
        "coords": coords,
        "features": features,
        "n_tokens": len(tokens),
        "n_frontier": len(frontier),
        "globals": gl,
        "legal_ids": legal_ids,
        "slots": slots,
        "kinds": kinds,
    }


def _write_features(b: Board, v, sl, mine) -> None:
    for s in range(4):
        r = sl[s]
        if r is None:
            continue
        o = 18 + 6 * s
        v[o] = b.open_edges(r)
        v[o + 1] = b.tile_count(r)
        v[o + 2] = b.pennants(r)
        v[o + 3], v[o + 4] = mine(r)
        v[o + 5] = int(v[o] == 0)
    for h in range(8):
        r = sl[4 + h]
        if r is None:
            continue
        o = 42 + 4 * h
        v[o], v[o + 1] = mine(r)
        cities = b.adjacent_cities(r)
        v[o + 2] = sum(b.open_edges(c) == 0 for c in cities)
        v[o + 3] = len(cities) - v[o + 2]


def aux_targets(position: cc.Game, obs: dict, final: cc.Game, placements: list) -> dict:
    """補助の教師を、終局の盤と「置かれたミープル」（player, x, y, slot の列。対局の全手）だけから求める。

    地物に置かれたミープルは、その地物が得点されるまで残る（完成した地物には置けず、得点で全部戻る）ので、
    得点したときの多数派は「終局の地物に置かれたミープル全部」の多数派と同じ。
    """
    fb = Board(final.tiles().tolist())
    me = position.player
    placed = {}
    for pl, x, y, slot in placements:
        root = fb.find((x, y, piece_at(fb.board[(x, y)], slot)))
        placed.setdefault(root, [0, 0])[pl] += 1
    n = obs["n_tokens"]
    owner = [[-1] * AUX_PLACES for _ in range(n)]
    complete = [[-1] * 5 for _ in range(n)]
    points = [[-1] * AUX_PLACES for _ in range(n)]
    filled = [-1] * n
    for i, (kind, x, y) in enumerate(obs["kinds"]):
        if kind == "frontier":
            filled[i] = int((x, y) in fb.board)
            continue
        for j, r in enumerate(obs["slots"][i]):
            if r is None:
                continue
            root = fb.find((r[0], r[1], r[2]))
            m = placed.get(root, [0, 0])
            done = fb.complete(root)
            if m[0] + m[1] == 0:
                o, pts = 0, 0
            else:
                won = [m[0] >= m[1], m[1] >= m[0]]
                o = (1 if won[me] else 0) | (2 if won[1 - me] else 0)
                pts = fb.end_points(root, done)
            owner[i][j] = o
            points[i][j] = min(pts, 127)
            if j < 4:
                complete[i][j] = int(done)
            elif j == 12:
                complete[i][4] = int(done)
    fs = list(final.scores)
    return {
        "aux_owner": owner,
        "aux_complete": complete,
        "aux_points": points,
        "aux_filled": filled,
        "final_scores": [fs[me], fs[1 - me]],
    }
