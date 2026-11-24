"""合法手の網羅（DESIGN §6-4）。

エンジンの表（FIT・SLOT など）や frontier を使わず、data/tiles.json からタイルを自前で回し、
盤上の全タイルの周囲の全マス × 4回転 × 14 slot を1つずつルールどおりに判定する。占有は盤全体の
連結成分を自前の Union-Find で求める。回転の重複は、回した結果の断片の集合が同一であること
（＝置いた後の局面が同一）を確かめて、最小の回転へ寄せる。
"""

import json
from pathlib import Path

import pytest
from conftest import DATA

import ccarcassonne as cc

ROOT = Path(__file__).resolve().parents[1]
RAW = json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]
REF = json.loads((DATA / "variants_reference.json").read_text())
CITY, ROAD, FIELD, MONASTERY = 1, 2, 3, 4
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))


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


def _ref_key(v: dict) -> frozenset:
    def city_sides(i):
        return frozenset(v["pieces"][i]["sides"])

    return frozenset(
        (p["kind"], frozenset(p["sides"]), frozenset(p["halves"]), p["pennant"], frozenset(city_sides(c) for c in p["city_adj"]))
        for p in v["pieces"]
    )


# ROT[type][r] = (断片の集合, 同じ形になる最小の回転)
ROT = []
for ti, raw in enumerate(RAW):
    shapes = [rotate(raw, r) for r in range(4)]
    canon = [min(q for q in range(4) if shapes[q] == shapes[r]) for r in range(4)]
    distinct = sorted(set(canon))
    # 参照の Variant（variant 番号＝回転）と、重複を除いた回転が一致する
    assert [_ref_key(v) for v in REF["types"][ti]["variants"]] == [shapes[r] for r in distinct]
    ROT.append([(shapes[r], canon[r]) for r in range(4)])


def board_components(g: cc.Game):
    """盤上の全断片の連結成分と、ミープルのいる成分。断片は (x, y, piece) で、piece は断片のタプル。"""
    board = {(x, y): ROT[t][r][0] for x, y, t, r in g.tiles().tolist()}
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (x, y), pieces in board.items():
        for p in pieces:
            parent[(x, y, p)] = (x, y, p)
    for (x, y), pieces in board.items():
        for s, (dx, dy) in enumerate(DIRS):
            nb = board.get((x + dx, y + dy))
            if nb is None:
                continue
            os_ = (s + 2) % 4
            for p in pieces:
                for q in nb:
                    joined = (s in p[1] and os_ in q[1]) or any(
                        (s * 2 + h) in p[2] and (os_ * 2 + 1 - h) in q[2] for h in (0, 1)
                    )
                    if joined:
                        parent[find((x, y, p))] = find((x + dx, y + dy, q))
    occupied = set()
    for _, x, y, slot in g.meeples().tolist():
        (p,) = [p for p in board[(x, y)] if slot_of(p) == slot]
        occupied.add(find((x, y, p)))
    return board, find, occupied


def naive_moves(g: cc.Game) -> set[int]:
    if g.phase != cc.AWAIT_MOVE:
        return set()
    board, find, occupied = board_components(g)
    can = g.supply[g.player] > 0
    cells = {(x + dx, y + dy) for x, y in board for dx, dy in DIRS} - set(board)
    out = set()
    for x, y in cells:
        for r in range(4):
            pieces, canon = ROT[g.cur_type][r]
            nbs = [board.get((x + dx, y + dy)) for dx, dy in DIRS]
            if any(nb is not None and edge(nb, (s + 2) % 4) != edge(pieces, s) for s, nb in enumerate(nbs)):
                continue
            for slot in range(14):
                if slot == 0:
                    out.add(cc.pack_move(x, y, canon, 0))
                    continue
                cand = [p for p in pieces if slot_of(p) == slot]
                if not can or not cand:
                    continue
                (p,) = cand
                touching = set()
                for s, nb in enumerate(nbs):
                    if nb is None:
                        continue
                    os_ = (s + 2) % 4
                    nx, ny = x + DIRS[s][0], y + DIRS[s][1]
                    for q in nb:
                        if (s in p[1] and os_ in q[1]) or any(
                            (s * 2 + h) in p[2] and (os_ * 2 + 1 - h) in q[2] for h in (0, 1)
                        ):
                            touching.add(find((nx, ny, q)))
                if not touching & occupied:
                    out.add(cc.pack_move(x, y, canon, slot))
    return out


def check_position(g: cc.Game) -> None:
    gen = g.legal_moves().tolist()
    assert len(gen) == len(set(gen)), "重複した手"
    expected = naive_moves(g)
    assert set(gen) == expected
    xs = {x for x, _, _, _ in g.tiles().tolist()}
    ys = {y for _, y, _, _ in g.tiles().tolist()}
    for x in range(min(xs) - 1, max(xs) + 2):
        for y in range(min(ys) - 1, max(ys) + 2):
            for r in range(4):
                for slot in range(14):
                    m = cc.pack_move(x, y, r, slot)
                    assert g.is_legal(m) == (m in expected), cc.unpack_move(m)


@pytest.mark.parametrize("block", range(4))
def test_gen_moves_is_exhaustive(block):
    probs = (0.0, 0.3, 0.6, 1.0)
    for seed in range(block * 50, block * 50 + 50):  # 計200局
        p = probs[seed % 4]
        g = cc.Game()
        rng = cc.Rng(seed)
        while g.phase != cc.OVER:
            g.draw_random(rng)
            check_position(g)
            moves = g.legal_moves().tolist()
            with_meeple = [m for m in moves if m & 15]
            pool = with_meeple if with_meeple and rng.below(1000) < p * 1000 else [m for m in moves if not m & 15]
            g.apply(pool[rng.below(len(pool))])
        assert len(g.legal_moves()) == 0
