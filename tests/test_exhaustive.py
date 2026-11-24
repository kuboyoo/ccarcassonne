"""合法手の網羅（DESIGN §6-4）。

エンジンの表（FIT・SLOT など）や frontier を使わず（tests/naive.py）、盤上の全タイルの周囲の全マス
× 4回転 × 断片を1つずつルールどおりに判定する。占有は盤全体の連結成分を自前の Union-Find で求める。
回転の重複は、回した結果の断片の集合が同一であること（＝置いた後の局面が同一）を確かめて、最小の回転へ寄せる。
"""

import json

import pytest
from conftest import DATA
from naive import DIRS, RAW, ROT, Board, joined, piece_at, slot_of

import ccarcassonne as cc

REF = json.loads((DATA / "variants_reference.json").read_text())


def _ref_key(v: dict) -> frozenset:
    def city_sides(i):
        return frozenset(v["pieces"][i]["sides"])

    return frozenset(
        (p["kind"], frozenset(p["sides"]), frozenset(p["halves"]), p["pennant"], frozenset(city_sides(c) for c in p["city_adj"]))
        for p in v["pieces"]
    )


def test_rotations_match_reference():
    # 参照の Variant（variant 番号＝回転）と、重複を除いた回転が一致する
    for ti in range(len(RAW)):
        distinct = sorted({canon for _, canon in ROT[ti]})
        assert [_ref_key(v) for v in REF["types"][ti]["variants"]] == [ROT[ti][r][0] for r in distinct]


def naive_moves(g: cc.Game) -> set[int]:
    if g.phase != cc.AWAIT_MOVE:
        return set()
    b = Board(g.tiles().tolist())
    occupied = {b.find((x, y, piece_at(b.board[(x, y)], slot))) for _, x, y, slot in g.meeples().tolist()}
    can = g.supply[g.player] > 0
    out = set()
    for x, y in b.frontier():
        for r in range(4):
            pieces, canon = ROT[g.cur_type][r]
            if not b.fits(x, y, pieces):
                continue
            out.add(cc.pack_move(x, y, canon, 0))
            if not can:
                continue
            for p in pieces:
                touching = set()
                for s, (dx, dy) in enumerate(DIRS):
                    nb = b.board.get((x + dx, y + dy))
                    for q in nb or ():
                        if joined(p, q, s):
                            touching.add(b.find((x + dx, y + dy, q)))
                if not touching & occupied:
                    out.add(cc.pack_move(x, y, canon, slot_of(p)))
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
