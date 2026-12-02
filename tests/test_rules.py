"""勝敗の規則（docs/RULES.md「勝敗」、docs/DESIGN.md §6 の 12）: 同点は後手（player 1）の勝ち。"""

import hashlib

import numpy as np
import pytest
from search_helpers import search
from solver_helpers import after, endgame_positions

import ccarcassonne as cc

SCORE_OFFSET = 10  # State の score[2]（docs/DESIGN.md §4）


def expected_winner(scores):
    """テスト側の独立な定義: 得点の多い方、同点は後手。"""
    return 0 if scores[0] > scores[1] else 1


def finished_games(n, seed):
    """乱択（偶数番）と貪欲法（奇数番）で終局まで打った局。"""
    rng = cc.Rng(seed)
    out = []
    for i in range(n):
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            g.apply(cc.greedy_move(g, rng, 1.0 if i % 2 == 0 else 0.0, 1.0))
        out.append(g)
    return out


def test_rules_version_and_fingerprint():
    assert cc.RULES_VERSION == 2
    assert cc.OBSERVATION_FINGERPRINT == "17b91db71a60a30e"  # 勝敗の規則は観測を変えない


def test_winner_matches_definition_including_ties():
    games = finished_games(400, seed=7)
    ties = 0
    for g in games:
        assert g.winner() == expected_winner(g.scores)
        ties += g.scores[0] == g.scores[1]
    assert ties > 0  # 同点の局を含む


def test_winner_before_end_is_error():
    g = cc.Game()
    with pytest.raises(ValueError):
        g.winner()  # AWAIT_DRAW
    g.draw_random(cc.Rng(1))
    with pytest.raises(ValueError):
        g.winner()  # AWAIT_MOVE


def test_winners_of_bundle():
    b = cc.play_greedy_games(300, seed=3, epsilon=0.3)
    fs = b["final_scores"]
    w = cc.winners(fs)
    assert w.dtype == np.int8 and w.shape == (300,)
    assert w.tolist() == [expected_winner(s) for s in fs.tolist()]
    assert cc.winners(np.array([[5, 5], [6, 5], [5, 6]])).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        cc.winners(np.zeros((3, 3), np.int32))


# ---- 同点が最善の終盤（最後の1手）: 先手番は勝てず、後手番は勝つ ---------------------------------


def with_scores(g, scores):
    b = bytearray(g.snapshot())
    b[SCORE_OFFSET:SCORE_OFFSET + 4] = np.array(scores, np.int16).tobytes()
    out = cc.Game.from_snapshot(bytes(b))
    assert out.scores == tuple(scores)
    return out


def tie_best_positions(count, seed):
    """山札が空の AWAIT_MOVE の局面の得点をずらし、手番の人の最善の最終得点差がちょうど 0 になるようにしたもの。"""
    out = []
    for g in endgame_positions(0, count, seed=seed):
        me = g.player
        best = max(after(g, m).scores[me] - after(g, m).scores[1 - me] for m in g.legal_moves().tolist())
        s = list(g.scores)
        if best > 0:
            s[1 - me] += best
        else:
            s[me] -= best
        out.append(with_scores(g, s))
    return out


@pytest.fixture(scope="module")
def tie_best():
    pos = tie_best_positions(24, seed=31)
    assert {g.player for g in pos} == {0, 1}
    return pos


def test_tie_best_terminal_winner(tie_best):
    for g in tie_best:
        me = g.player
        diffs = {m: after(g, m).scores[me] - after(g, m).scores[1 - me] for m in g.legal_moves().tolist()}
        assert max(diffs.values()) == 0
        for m, d in diffs.items():
            if d == 0:
                assert after(g, m).winner() == 1


def test_search_tie_is_second_player_win(tie_best):
    """探索の終局の値: 同点で終わる手は先手番から見て −1、後手番から見て +1。"""
    for g in tie_best:
        me = g.player
        s = search(g, 2000, root_expand_all=True)
        moves, visits, q = s.root_moves(0).tolist(), s.root_visits(0).tolist(), s.root_q(0).tolist()
        for m, n, v in zip(moves, visits, q):
            if not n:
                continue
            c = after(g, m)
            assert v == (1.0 if c.winner() == me else -1.0)
        if me == 0:
            assert all(v == -1.0 for v, n in zip(q, visits) if n) and s.root_value(0) < -0.9
        else:
            assert s.root_value(0) > 0.6


def test_solver_tie_is_second_player_win(tie_best):
    for g in tie_best:
        res = cc.solve(g, 0, 1)
        assert res["expected_score_diff"] == 0.0
        if g.player == 0:
            assert res["status"] == cc.PROVEN_LOSS and res["win_prob"] == 0.0
        else:
            assert res["status"] == cc.PROVEN_WIN and res["win_prob"] == 1.0
        assert after(g, res["best_move"]).winner() == 1


# ---- 同点の終局が木に現れない探索は変更前（0136ddf）とビット一致 --------------------------------

# 0136ddf を別の場所にビルドして、下の search_digest で求めた値（中盤。400探索では終局に届かない）
SEARCH_DIGESTS = {60: "f1e1a5ba0d6c0afa", 40: "19a3ae0248403c6d", 20: "9edce2f93c669535"}
CONFIGS = {"default": {}, "lb1_all": dict(leaf_batch=1, root_expand_all=True), "wide": dict(c_puct=1.5, leaf_batch=8)}


def _eval(batch):
    g = batch["globals"].astype(np.float64)
    values = np.tanh((g[:, 55] - g[:, 56]) / 10.0).astype(np.float32)
    n = np.diff(batch["legal_offsets"])
    return np.repeat(1.0 / np.maximum(n, 1), n).astype(np.float32), values


def _position(seed, r):
    rng = cc.Rng(seed)
    g = cc.Game()
    while True:
        g.draw_random(rng)
        if sum(g.remaining) <= r:
            return g
        g.apply(cc.greedy_move(g, rng, 0.3, 1.0))


def search_digest(r):
    total = hashlib.blake2b(digest_size=8)
    for seed in range(4):
        g = _position(seed, r)
        for cfg in CONFIGS.values():
            s = cc.SearchSession(cc.SearchConfig(**cfg))
            s.set_root(0, g, 400, True, seed)
            while not s.all_done():
                s.apply(*_eval(s.collect()))
            h = hashlib.blake2b(digest_size=8)
            for a in (s.root_moves(0), s.root_visits(0), s.root_q(0), np.float64(s.root_value(0))):
                h.update(np.ascontiguousarray(a).tobytes())
            total.update(h.hexdigest().encode())
    return total.hexdigest()


@pytest.mark.parametrize("r", sorted(SEARCH_DIGESTS))
def test_midgame_search_unchanged(r):
    assert search_digest(r) == SEARCH_DIGESTS[r]
