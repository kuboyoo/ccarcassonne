"""性質（DESIGN §6-4）。"""

import math

import pytest

import ccarcassonne as cc
from ccarcassonne import pack_move as mv

CITY_TOP, FULL_CITY = 14, 21


def random_game(seed: int, stop: int | None = None) -> cc.Game:
    g = cc.Game()
    rng = cc.Rng(seed)
    n = 0
    while g.phase != cc.OVER and n != stop:
        g.draw_random(rng)
        moves = g.legal_moves()
        g.apply(int(moves[rng.below(len(moves))]))
        n += 1
    return g


def test_copy_is_independent():
    g = random_game(3, stop=20)
    c = g.copy()
    before = (g.snapshot(), c.snapshot())
    assert before[0] == before[1]
    c.draw_random(cc.Rng(9))
    c.apply(int(c.legal_moves()[0]))
    assert g.snapshot() == before[0]
    assert c.snapshot() != before[0]


def test_snapshot_roundtrip():
    g = random_game(5, stop=30)
    snap = g.snapshot()
    h = cc.Game.from_snapshot(snap)
    assert h.snapshot() == snap
    assert h.tiles().tolist() == g.tiles().tolist()
    assert list(h.remaining) == list(g.remaining)
    r1, r2 = cc.Rng(11), cc.Rng(11)
    g.draw_random(r1)
    h.draw_random(r2)
    assert sorted(g.legal_moves().tolist()) == sorted(h.legal_moves().tolist())
    with pytest.raises(ValueError):
        cc.Game.from_snapshot(snap[:-1])


def test_chance_outcomes_match_draw_random():
    g = cc.Game()
    g.draw(CITY_TOP)
    g.apply(mv(0, 1, 2, 0))  # 全面都市が置けなくなる（捨てて引き直しが起きる）
    types, weights = g.chance_outcomes()
    total = sum(weights)
    assert FULL_CITY not in list(types)
    rng = cc.Rng(123)
    n = 40000
    counts = dict.fromkeys(types.tolist(), 0)
    discarded = 0
    for _ in range(n):
        c = g.copy()
        t = c.draw_random(rng)
        counts[t] += 1
        discarded += c.remaining[FULL_CITY] == 0
    for t, w in zip(types.tolist(), weights.tolist()):
        p = w / total
        assert abs(counts[t] / n - p) < 5 * math.sqrt(p * (1 - p) / n), t
    assert discarded > 0  # 置けないタイルを捨てて引き直した


def test_meeples_return_at_game_end():
    for seed in range(20):
        g = cc.Game()
        rng = cc.Rng(seed)
        while g.phase != cc.OVER:
            g.draw_random(rng)
            moves = g.legal_moves()
            g.apply(int(moves[rng.below(len(moves))]))
            assert all(0 <= s <= 7 for s in g.supply)
        assert list(g.supply) == [7, 7]
        assert sum(g.remaining) == 0
