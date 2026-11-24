"""棋譜の束からの再生と符号化（docs/OBSERVATION.md「API」の encode_positions）。"""

import numpy as np
import pytest
from records import bundle, replay, trace_games, unbundle

import ccarcassonne as cc

T = 224
OBS_KEYS = ("tokens", "coords", "features", "n_tokens", "n_frontier", "globals", "legal_ids", "legal_offsets")


def requests(games, every=5):
    gi, ply, phase, syms, states = [], [], [], [], []
    for i, game in enumerate(games):
        for k, (before, after) in enumerate(replay(game)):
            if k % every:
                continue
            for ph, pos in ((cc.AWAIT_MOVE, before), (cc.AWAIT_DRAW, after)):
                if pos.phase == cc.OVER:
                    continue
                gi.append(i)
                ply.append(k)
                phase.append(ph)
                syms.append((i + k + ph) % 8)
                states.append(pos)
    return gi, ply, phase, syms, states


def test_matches_stepwise_encode():
    games = trace_games()[:6]
    gi, ply, phase, syms, states = requests(games)
    got = cc.encode_positions(bundle(games), gi, ply, phase, syms, T)
    want = cc.encode(states, syms, T)
    for k in OBS_KEYS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    for row, (i, pos) in enumerate(zip(gi, states)):
        fs = games[i]["final_scores"]
        assert got["final_scores"][row].tolist() == [fs[pos.player], fs[1 - pos.player]]


def test_threads_do_not_change_result():
    games = trace_games()[:8]
    gi, ply, phase, syms, _ = requests(games, every=3)
    b = bundle(games)
    one = cc.encode_positions(b, gi, ply, phase, syms, T, threads=1)
    many = cc.encode_positions(b, gi, ply, phase, syms, T, threads=16)
    assert set(one) == set(many)
    for k in one:
        np.testing.assert_array_equal(one[k], many[k], err_msg=k)


def test_rejects_wrong_records():
    games = trace_games()[:2]
    good = bundle(games)
    cc.encode_positions(good, [1], [3], [cc.AWAIT_MOVE], [0], T)

    bad = {k: v.copy() for k, v in good.items()}
    bad["final_scores"][1, 0] += 1
    with pytest.raises(ValueError, match="最終得点"):
        cc.encode_positions(bad, [1], [3], [cc.AWAIT_MOVE], [0], T)
    cc.encode_positions(bad, [0], [3], [cc.AWAIT_MOVE], [0], T)  # 別の局は正しい

    bad = {k: v.copy() for k, v in good.items()}
    lo = int(good["game_offsets"][1])
    bad["moves"][lo + 5] = cc.pack_move(30, 30, 0, 0)
    with pytest.raises(ValueError):
        cc.encode_positions(bad, [1], [0], [cc.AWAIT_MOVE], [0], T)

    n = int(good["game_offsets"][1])
    with pytest.raises(ValueError):  # 最後の手の直後は終局
        cc.encode_positions(good, [0], [n - 1], [cc.AWAIT_DRAW], [0], T)
    cc.encode_positions(good, [0], [n - 1], [cc.AWAIT_MOVE], [0], T)
    for args in (([2], [0]), ([0], [n]), ([0], [-1])):
        with pytest.raises(ValueError):
            cc.encode_positions(good, args[0], args[1], [cc.AWAIT_MOVE], [0], T)
    with pytest.raises(ValueError):
        cc.encode_positions(good, [0], [3], [cc.AWAIT_MOVE], [0], 8)  # T が足りない


def test_discards_are_replayed():
    # 置けないタイルの捨てを含む棋譜（貪欲法の束から探す。約25局に1回）
    b = cc.play_greedy_games(300, seed=3, epsilon=0.0)
    k = int(np.flatnonzero(np.diff(b["discard_offsets"]))[0])
    gi = int(np.searchsorted(b["game_offsets"], k, side="right")) - 1
    lo = int(b["game_offsets"][gi])
    game = unbundle(b)[gi]
    steps = replay(game)
    plies = [k - lo - 1, k - lo]
    got = cc.encode_positions(b, [gi, gi], plies, [cc.AWAIT_DRAW, cc.AWAIT_MOVE], [0, 0], T)
    want = cc.encode([steps[plies[0]][1], steps[plies[1]][0]], [0, 0], T)
    for key in OBS_KEYS:
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)
    assert got["globals"][0, 50] > got["globals"][1, 50] + 1  # 捨てた分だけ山札が減る
