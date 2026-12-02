"""終盤の読み切りのテスト用の補助（docs/SOLVER.md「検証」）。

素朴な全探索は読み切りと独立に書く: Python の分数で (勝つ確率, 期待得点差) の辞書式の期待値つき最大最小。枝刈りなし、
引きは厳密（置けない種類は1枚捨てて同じ人が引き直す）。
"""

from fractions import Fraction

import ccarcassonne as cc

# State の先頭の並び（docs/DESIGN.md §4）: phase, player, cur_type, n_tiles, n_remaining, ... remaining[24] は 16 バイト目から。
N_REMAINING_OFFSET = 4
REMAINING_OFFSET = 16


def terminal(g, me):
    """終局の値 (勝ち 1・負け 0, 得点差)（me から見る。同点は後手の勝ち）。"""
    s = g.scores
    return (Fraction(int(g.winner() == me)), Fraction(s[me] - s[1 - me]))


def after(g, m):
    c = g.copy()
    c.apply_trusted(m)
    return c


def move_values(g, me=None, exact_discard=True):
    """AWAIT_MOVE の局面 g の各合法手の値 {手: (勝つ確率, 期待得点差)}（me から見る。既定は g の手番）。"""
    me = g.player if me is None else me
    return {m: placed_value(after(g, m), me, exact_discard) for m in g.legal_moves().tolist()}


def decision_value(g, me, exact_discard):
    values = move_values(g, me, exact_discard).values()
    return max(values) if g.player == me else min(values)


def placed_value(c, me, exact_discard):
    """置いた直後（AWAIT_DRAW か OVER）の局面 c の値。"""
    if c.phase == cc.OVER:
        return terminal(c, me)
    return chance_value(c, me, exact_discard)


def chance_value(c, me, exact_discard):
    """引きの節点。exact_discard=False は探索の確率節点の近似（置ける種類だけから引き、捨てない）。"""
    placeable = c.placeable_mask()
    if exact_discard:
        outcomes = [(t, n) for t, n in enumerate(c.remaining) if n > 0]
    else:
        types, weights = c.chance_outcomes()
        outcomes = list(zip(types.tolist(), weights.tolist()))
    total = sum(n for _, n in outcomes)
    w = d = Fraction(0)
    for t, n in outcomes:
        child = c.copy()
        if placeable >> t & 1:
            child.draw(t)
            v = decision_value(child, me, exact_discard)
        else:
            child.discard(t)
            v = chance_value(child, me, exact_discard)
        w += n * v[0]
        d += n * v[1]
    return (w / total, d / total)


def best(values):
    """最善の値と、その値の手の集合。"""
    v = max(values.values())
    return v, {m for m, x in values.items() if x == v}


def deck_size(g):
    return sum(g.remaining)


def endgame_positions(r, count, seed, max_moves=10**9, keep=lambda g: True):
    """乱択と貪欲法（epsilon・meeple_cost を局ごとに乱択）で打った対局の、山札の残りが r 枚の AWAIT_MOVE の局面。"""
    rng = cc.Rng(seed)
    out = []
    while len(out) < count:
        eps = [0.0, 0.1, 0.3, 1.0][rng.below(4)]
        cost = [0.0, 1.0, 2.5][rng.below(3)]
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            if deck_size(g) <= r:
                break
            g.apply(cc.greedy_move(g, rng, eps, cost))
        if g.phase == cc.AWAIT_MOVE and deck_size(g) == r and len(g.legal_moves()) <= max_moves and keep(g):
            out.append(g)
    return out


def _with_remaining(g, rem):
    b = bytearray(g.snapshot())
    b[REMAINING_OFFSET:REMAINING_OFFSET + cc.NUM_TYPES] = bytes(rem)
    b[N_REMAINING_OFFSET] = sum(rem)
    out = cc.Game.from_snapshot(bytes(b))
    assert list(out.remaining) == list(rem)
    return out


def with_deck(g, deck):
    """山札の中身を deck（{種類: 枚数}）に書き換えた局面（手書きの場面用）。置いた枚数＋手持ち＋山札は72枚を超えない
    （局面の固定長の配列に収まる）。"""
    assert len(g.tiles()) + 1 + sum(deck.values()) <= 72
    return _with_remaining(g, [deck.get(t, 0) for t in range(cc.NUM_TYPES)])


def placeable_types(g):
    """今の盤で置ける種類の集合（山札の中身に依らない。置かずに placeable_mask を見るだけ）。"""
    mask = _with_remaining(g, [1] * cc.NUM_TYPES).placeable_mask()
    return {t for t in range(cc.NUM_TYPES) if mask >> t & 1}


def result_key(res):
    """ビット一致の比較用（NaN も一致とみなす）。"""
    import struct

    return (res["status"], res["best_move"], struct.pack("<d", res["win_prob"]), struct.pack("<d", res["expected_score_diff"]))
