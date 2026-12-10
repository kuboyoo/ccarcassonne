"""終盤の読み切り（docs/SOLVER.md「検証」）。素朴な全探索は tests/solver_helpers.py。"""

import json
import math
import sys
from pathlib import Path

import pytest
from solver_helpers import (
    after,
    best,
    endgame_positions,
    move_values,
    placeable_types,
    result_key,
    terminal,
    with_deck,
)

import ccarcassonne as cc

ROOT = Path(__file__).resolve().parents[1]
STATUSES = (cc.PROVEN_WIN, cc.PROVEN_LOSS, cc.SOLVED, cc.TIMEOUT, cc.UNPROVEN)


def solve(g, threads=1, **kw):
    return cc.solve(g, 0, threads, **kw)


def check_against_naive(g, res=None, score_diff=True, values=None):
    """読み切りの値が素朴な全探索と一致し、最善手が最善の手の集合に入る（score_diff=False は勝つ確率だけで比べる）。"""
    values = values or move_values(g)
    if not score_diff:
        values = {m: (v[0],) for m, v in values.items()}
    top, moves = best(values)
    res = res or solve(g, score_diff=score_diff)
    assert res["win_prob"] == float(top[0])
    if score_diff:
        assert res["expected_score_diff"] == float(top[1])
    else:
        assert math.isnan(res["expected_score_diff"])
    assert res["best_move"] in moves
    expect = cc.PROVEN_WIN if top[0] == 1 else cc.PROVEN_LOSS if top[0] == 0 else cc.SOLVED
    assert res["status"] == expect
    return values


# ---- 素朴な全探索との一致 ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def r0():
    return endgame_positions(0, 120, seed=10)


@pytest.fixture(scope="module")
def r1():
    return endgame_positions(1, 60, seed=11, max_moves=40)


@pytest.fixture(scope="module")
def r2():
    return endgame_positions(2, 20, seed=12, max_moves=16)


@pytest.fixture(scope="module")
def r3():
    return endgame_positions(3, 2, seed=13, max_moves=8)


def test_matches_naive_r0(r0):
    for g in r0:
        check_against_naive(g)


def test_matches_naive_r1(r1):
    for g in r1:
        check_against_naive(g)


def test_matches_naive_r2(r2):
    for g in r2:
        values = check_against_naive(g)
        check_against_naive(g, score_diff=False, values=values)


def test_matches_naive_r3_sampled(r3):
    for g in r3:
        values = check_against_naive(g)
        check_against_naive(g, score_diff=False, values=values)


def test_last_move_is_best_final_diff(r0):
    """最後の1手の専用経路: 全合法手を置いた終局の得点差の最大。"""
    for g in r0:
        me = g.player
        diffs = {}
        for m in g.legal_moves().tolist():
            c = after(g, m)
            assert c.phase == cc.OVER
            diffs[m] = c.scores[me] - c.scores[1 - me]
        res = solve(g)
        top = max(diffs.values())
        assert res["expected_score_diff"] == top
        assert diffs[res["best_move"]] == top
        assert res["win_prob"] == (1.0 if after(g, res["best_move"]).winner() == me else 0.0)


def test_restricted_root_moves(r1):
    """moves で根の手を限ると、その手の厳密な値になる。"""
    for g in r1[:15]:
        values = move_values(g)
        for m in list(values)[:4]:
            res = solve(g, moves=[m])
            assert res["best_move"] == m
            assert (res["win_prob"], res["expected_score_diff"]) == tuple(float(x) for x in values[m])


# ---- ビット一致と整合 -----------------------------------------------------------------------


def test_bit_identical_threads_and_pruning(r1, r2):
    positions = r1[:20] + r2[:10] + endgame_positions(3, 2, seed=21, max_moves=8)
    for g in positions:
        ref = result_key(solve(g, threads=1))
        assert result_key(solve(g, threads=8)) == ref
        assert result_key(solve(g, threads=1, prune=False)) == ref
        assert result_key(solve(g, threads=8, prune=False)) == ref
        ref = result_key(solve(g, threads=1, score_diff=False))
        assert result_key(solve(g, threads=8, score_diff=False)) == ref
        assert result_key(solve(g, threads=3, score_diff=False, prune=False)) == ref


def test_proof_matches_exact(r1, r2):
    """必勝 ⇔ 勝つ確率が厳密に1、必敗 ⇔ 0。証明だけの結果と厳密値が食い違わない。"""
    seen = set()
    for g in r1 + r2 + endgame_positions(3, 6, seed=22, max_moves=40):
        ex = solve(g, score_diff=False)
        pr = solve(g, exact=False)
        seen.add(ex["status"])
        if ex["win_prob"] == 1.0:
            assert ex["status"] == pr["status"] == cc.PROVEN_WIN
        elif ex["win_prob"] == 0.0:
            assert ex["status"] == pr["status"] == cc.PROVEN_LOSS
        else:
            assert ex["status"] == cc.SOLVED and pr["status"] == cc.UNPROVEN
            assert pr["best_move"] is None and math.isnan(pr["win_prob"])
        if pr["status"] == cc.PROVEN_WIN:
            assert pr["win_prob"] == 1.0 and math.isnan(pr["expected_score_diff"])
            assert solve(g, score_diff=False, moves=[pr["best_move"]])["win_prob"] == 1.0  # 証明だけの手も必勝の手
    assert {cc.PROVEN_WIN, cc.PROVEN_LOSS, cc.SOLVED} <= seen


# ---- 捨てが起きる局面 ---------------------------------------------------------------------


# 盤に今は置けない種類がある終盤を作る seed（自然には稀: r = 1 の盤 3,000 に 10）。r = 2 の盤では 311 と 1484 だけ。
UNPLACEABLE_SEEDS = {1: (311, 346, 534, 1373, 1484, 1516, 1834, 1927), 2: (311, 1484)}  # max_moves は r=1 で 40、r=2 で 80


def unplaceable_boards(r):
    """山札が r 枚の局面（盤・置けない種類・置ける種類）。山札は r 枚まで書き換えられる（72枚を超えない）。"""
    out = []
    for seed in UNPLACEABLE_SEEDS[r]:
        g = endgame_positions(r, 1, seed=seed, max_moves=40 * r)[0]  # seed はこの max_moves で探した
        ok = placeable_types(g)
        bad = sorted(set(range(cc.NUM_TYPES)) - ok)
        assert bad
        out.append((g, bad, sorted(ok)))
    return out


def test_early_end_counts_all_remaining_orders():
    """残り 3 枚。2 枚を残して終局する勝ち筋を 1 通りと数えると、勝率 1/3 の次善手を選ぶ。"""
    g = cc.from_cpn((ROOT / "tests/data/early_endgame.cpn").read_text().strip())
    best_move = cc.pack_move(0, 5, 2, 0)
    result = solve(g, score_diff=False)
    assert (result["win_prob"], result["best_move"]) == (0.5, best_move)
    values = move_values(g)
    check_against_naive(g, result, score_diff=False, values=values)
    check_against_naive(g, values=values)


def test_scene_only_unplaceable_tile_left():
    """山札に置けない種類が1枚だけ: 置いた後も置けなければ即終局、置けるようになれば相手が最後の1枚を置く。"""
    ended = 0
    for board, bad, _ in unplaceable_boards(1):
        g = with_deck(board, {bad[0]: 1})
        me = g.player
        hand = {}
        for m in g.legal_moves().tolist():
            c = after(g, m)
            if c.phase == cc.OVER:
                ended += 1
                hand[m] = terminal(c, me)
            else:  # 置いたことで置けるようになった: 相手が引いて最後の1手
                c.draw(bad[0])
                hand[m] = min(terminal(after(c, k), me) for k in c.legal_moves().tolist())
        assert hand == move_values(g)
        check_against_naive(g)
    assert ended > 0


def test_scene_mixed_deck_differs_from_approximation():
    """置けない種類と置ける種類が混ざる山札: 厳密な捨てで素朴な全探索と一致し、捨てない近似とは値が食い違う場面がある。"""
    differs = 0
    for board, bad, ok in unplaceable_boards(2):
        for t in ok[:6]:
            g = with_deck(board, {bad[0]: 1, t: 1})
            values = check_against_naive(g)
            approx = move_values(g, exact_discard=False)
            differs += best(approx)[0] != best(values)[0]
    assert differs > 0


# ---- 期限 -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def deep():
    """r = 5 の重い局面。"""
    return endgame_positions(5, 2, seed=41, keep=lambda g: len(g.legal_moves()) >= 40)


def test_timeout_by_nodes(deep):
    for g in deep:
        res = cc.solve(g, 0, 4, max_nodes=100)
        assert res["status"] == cc.TIMEOUT
        assert res["best_move"] is None
        assert math.isnan(res["win_prob"]) and math.isnan(res["expected_score_diff"])


def test_timeout_by_time(deep):
    """期限が短いと TIMEOUT を返す（解けたなら厳密な値と一致する。途中の値を厳密と偽らない）。"""
    for g in deep:
        res = cc.solve(g, 1, 2)
        assert res["status"] == cc.TIMEOUT and res["best_move"] is None
        assert res["elapsed_ms"] < 500


def test_proven_but_score_diff_timed_out():
    """証明が済んで期待得点差（手順 4）の途中で止まったら、必勝の手を返し、期待得点差は NaN。"""
    for g in endgame_positions(3, 40, seed=42, keep=lambda g: len(g.legal_moves()) >= 20):
        proof = solve(g, exact=False)
        if proof["status"] != cc.PROVEN_WIN:
            continue
        full = solve(g)
        if full["nodes"] < proof["nodes"] + 5000:
            continue
        res = solve(g, max_nodes=proof["nodes"] + 1)
        assert res["status"] == cc.PROVEN_WIN and res["best_move"] == proof["best_move"]
        assert res["win_prob"] == 1.0 and math.isnan(res["expected_score_diff"])
        return
    pytest.fail("場面が見つからない")


# ---- API -----------------------------------------------------------------------------------


def test_result_shape_and_errors(r1):
    g = r1[0]
    res = cc.solve(g, 1000, 2)
    assert set(res) == {"status", "best_move", "win_prob", "expected_score_diff", "nodes", "elapsed_ms"}
    assert res["status"] in STATUSES and res["nodes"] > 0 and res["elapsed_ms"] >= 0
    assert len(set(STATUSES)) == 5
    with pytest.raises(ValueError):
        cc.solve(cc.Game(), 0, 1)  # AWAIT_DRAW
    early = endgame_positions(11, 1, seed=1)[0]
    with pytest.raises(ValueError):
        cc.solve(early, 0, 1)  # r > 10
    with pytest.raises(ValueError):
        cc.solve(g, 0, 1, moves=[])
    with pytest.raises(ValueError):
        cc.solve(g, 0, 1, moves=[0])  # 合法でない手
    with pytest.raises(ValueError):
        cc.solve(g, -1, 1)


def test_solve_batch_matches_solve(r1, r2):
    games = r1[:10] + r2[:6]
    b = cc.solve_batch(games, 0, 4)
    assert set(b) == {"status", "best_move", "win_prob", "expected_score_diff", "nodes", "elapsed_ms"}
    for i, g in enumerate(games):
        one = solve(g)
        assert int(b["status"][i]) == one["status"]
        assert int(b["best_move"][i]) == one["best_move"]
        assert float(b["win_prob"][i]) == one["win_prob"]
        assert float(b["expected_score_diff"][i]) == one["expected_score_diff"]
    for g in endgame_positions(4, 1, seed=3, keep=lambda g: len(g.legal_moves()) >= 30):
        t = cc.solve_batch([g], 0, 1, max_nodes=100)
        assert int(t["status"][0]) == cc.TIMEOUT and int(t["best_move"][0]) == -1 and math.isnan(t["win_prob"][0])


def test_score_bound_fits_dmax():
    """1人が1局で取れる点の上限（断片ごとの上限の和）が DMAX = 1023 以下（docs/SOLVER.md「値の表し方」）。"""
    sys.path.insert(0, str(ROOT / "tools"))
    from gen_tiles import CITY, FIELD, MONASTERY, ROAD, _pieces, _rotate

    total = 0
    for t in json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]:
        for p in _pieces(_rotate(t, 0)):
            total += t["count"] * {CITY: 2 + 2 * p["pennant"], ROAD: 1, MONASTERY: 9, FIELD: 3 * len(p["city_adj"])}[p["kind"]]
    assert total == 396 <= 1023

