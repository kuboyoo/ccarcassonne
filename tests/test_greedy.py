"""貪欲法（docs/DESIGN.md §7）。"""

import numpy as np
from records import replay, unbundle

import ccarcassonne as cc

KEYS = ("draws", "discards", "discard_offsets", "moves", "game_offsets", "final_scores")


def test_greedy_move_maximizes_projected_margin():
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
            margins[m] = p[me] - p[1 - me]
        m = cc.greedy_move(g, rng, 0.0)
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
