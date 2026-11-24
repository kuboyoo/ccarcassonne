"""貪欲法（docs/DESIGN.md §7）。"""

import hashlib

import numpy as np
import pytest
from records import replay, unbundle

import ccarcassonne as cc

KEYS = ("draws", "discards", "discard_offsets", "moves", "game_offsets", "final_scores")


@pytest.mark.parametrize("cost", [0.0, 0.5, 2.5])
def test_greedy_move_maximizes_value(cost):
    rng = cc.Rng(7)
    g = cc.Game()
    checked = 0
    while g.phase != cc.OVER:
        g.draw_random(rng)
        me = g.player
        margins = {}
        for m in g.legal_moves().tolist():
            c = g.copy()
            c.apply(m)
            p = c.projected_scores()
            spent = g.supply[me] - c.supply[me]  # 負にもなる（以前のミープルが戻る手）
            margins[m] = p[me] - p[1 - me] - cost * spent
        m = cc.greedy_move(g, rng, 0.0, cost)
        assert margins[m] == max(margins.values())
        checked += 1
        g.apply(m)
    assert checked > 30


def test_epsilon_one_is_uniform_random():
    g = cc.Game()
    g.draw(19)
    rng = cc.Rng(1)
    legal = g.legal_moves().tolist()
    counts = dict.fromkeys(legal, 0)
    for _ in range(4000):
        counts[cc.greedy_move(g, rng, 1.0)] += 1
    assert min(counts.values()) > 0.5 * 4000 / len(legal)


def test_play_greedy_games_is_reproducible_and_replayable():
    a = cc.play_greedy_games(12, seed=11, epsilon=0.05, threads=1)
    b = cc.play_greedy_games(12, seed=11, epsilon=0.05, threads=6)
    c = cc.play_greedy_games(12, seed=12, epsilon=0.05, threads=6)
    assert set(a) == set(KEYS)
    dtypes = dict(draws=np.uint8, discards=np.uint8, discard_offsets=np.int32, moves=np.uint32,
                  game_offsets=np.int32, final_scores=np.int16)
    for k in KEYS:
        assert a[k].dtype == dtypes[k], k
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert not np.array_equal(a["moves"], c["moves"])
    assert a["final_scores"].shape == (12, 2) and len(a["game_offsets"]) == 13
    assert len(a["discard_offsets"]) == len(a["moves"]) + 1
    for game in unbundle(a):
        steps = replay(game)
        assert list(steps[-1][1].scores) == game["final_scores"]
    # 先頭の局は、同じ seed から1局だけ打っても同じ
    one = cc.play_greedy_games(1, seed=11, epsilon=0.05, threads=1)
    assert one["moves"].tolist() == a["moves"][: a["game_offsets"][1]].tolist()


def test_greedy_beats_random():
    rng = cc.Rng(2024)
    wins = 0
    n = 100
    for i in range(n):
        g = cc.Game()
        greedy_seat = i % 2
        while g.phase != cc.OVER:
            g.draw_random(rng)
            if g.player == greedy_seat:
                g.apply(cc.greedy_move(g, rng, 0.0))
            else:
                legal = g.legal_moves()
                g.apply(int(legal[rng.below(len(legal))]))
        s = g.scores
        wins += s[greedy_seat] > s[1 - greedy_seat]
    assert wins >= 90, wins


def bundle_hash(b) -> str:
    h = hashlib.blake2b(digest_size=8)
    for k in sorted(b):
        h.update(b[k].tobytes())
    return h.hexdigest()


def test_zero_cost_is_unchanged():
    # meeple_cost を足す前の実装で play_greedy_games(20, seed=11, epsilon=0.05, threads=1) を打った棋譜の束
    assert bundle_hash(cc.play_greedy_games(20, seed=11, epsilon=0.05, threads=1)) == "aaf485abf78f7ee8"
    assert bundle_hash(cc.play_greedy_games(20, seed=11, epsilon=[0.05, 0.05], meeple_cost=[0.0, 0.0])) == "aaf485abf78f7ee8"


def meeple_use(b, seat: int):
    """席 seat の (手持ち0で迎えた手番の割合, 手持ちが減った数の合計)。置いてすぐ戻るミープルは数えない。"""
    empty = turns = spent = 0
    for game in unbundle(b):
        for before, after in replay(game):
            if before.player != seat:
                continue
            turns += 1
            empty += before.supply[seat] == 0
            spent += max(0, before.supply[seat] - after.supply[seat])
    return empty / turns, spent


def test_cost_keeps_meeples():
    # 費用 0 は置けるかぎり置いて使い切る。費用を上げると手持ち0の手番と、置いて減らす数が減る
    use = [meeple_use(cc.play_greedy_games(40, seed=4, meeple_cost=c), 0) for c in (0.0, 1.0, 3.0)]
    assert use[0][0] > use[1][0] > use[2][0], use
    assert use[0][1] > use[2][1], use


def seat_wins(b, seat: int) -> int:
    fs = b["final_scores"]
    return int((fs[:, seat] > fs[:, 1 - seat]).sum())


def test_per_seat_parameters():
    b = cc.play_greedy_games(40, seed=6, epsilon=[1.0, 0.0])  # 先手は一様な乱択
    assert seat_wins(b, 1) >= 36
    b = cc.play_greedy_games(40, seed=6, meeple_cost=[0.0, 3.0])
    assert meeple_use(b, 0)[0] > meeple_use(b, 1)[0] + 0.2
    for bad in ([0.1, 0.2, 0.3], [], [-0.1], [1.5]):
        with pytest.raises(ValueError):
            cc.play_greedy_games(2, seed=1, epsilon=bad)


def test_meeple_cost_beats_zero_cost():
    a = cc.play_greedy_games(100, seed=8, meeple_cost=[0.5, 0.0])
    b = cc.play_greedy_games(100, seed=9, meeple_cost=[0.0, 0.5])
    wins = seat_wins(a, 0) + seat_wins(b, 1)
    assert wins > 100, wins  # 200局（先後半々）で勝ち越す。1000局で約54%
