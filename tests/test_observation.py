"""観測の符号化（docs/OBSERVATION.md）。テスト側の独立実装（tests/naive.py）と全要素を照合する。"""

import re
from pathlib import Path

import numpy as np
import pytest
from naive import observe
from records import replay, trace_games, unbundle

import ccarcassonne as cc

DOC = (Path(__file__).resolve().parents[1] / "docs" / "OBSERVATION.md").read_text()


def positions(games, every=7):
    out = []
    for game in games:
        for ply, (before, after) in enumerate(replay(game)):
            if ply % every == 0:
                out.append(before)
            if ply % every == 3 and after.phase != cc.OVER:
                out.append(after)
    return out


def greedy_games():
    return unbundle(cc.play_greedy_games(12, seed=5, epsilon=0.1, threads=1))


def check_against_naive(states):
    enc = cc.encode(states, [0] * len(states), 224)
    lo = enc["legal_offsets"].tolist()
    for i, g in enumerate(states):
        want = observe(g)
        n = want["n_tokens"]
        assert enc["n_tokens"][i] == n and enc["n_frontier"][i] == want["n_frontier"]
        for k in ("tokens", "coords", "features"):
            got = enc[k][i, :n].tolist()
            for j in range(n):
                assert got[j] == want[k][j], (k, i, j, want["kinds"][j])
        assert enc["globals"][i].tolist() == want["globals"]
        assert enc["legal_ids"][lo[i]:lo[i + 1]].tolist() == want["legal_ids"]
        # 詰め物
        assert not enc["tokens"][i, n:].any() and not enc["coords"][i, n:].any()
        assert (enc["features"][i, n:] == -1).all()


def test_matches_naive_on_traces():
    check_against_naive(positions(trace_games()[3:21], every=5))


def test_matches_naive_on_greedy_games():
    check_against_naive(positions(greedy_games(), every=5))


def test_shapes_and_dtypes():
    g = cc.Game()
    g.draw(14)
    h = g.copy()
    h.apply(int(h.legal_moves()[0]))
    enc = cc.encode([g, h], [0, 3], 16)
    want = {
        "tokens": (np.uint8, (2, 16, 88)),
        "coords": (np.int8, (2, 16, 2)),
        "features": (np.int16, (2, 16, 13)),
        "n_tokens": (np.int32, (2,)),
        "n_frontier": (np.int32, (2,)),
        "globals": (np.uint8, (2, 60)),
        "legal_ids": (np.int32, (len(g.legal_moves()),)),
        "legal_offsets": (np.int64, (3,)),
    }
    assert set(enc) == set(want)
    for k, (dt, shape) in want.items():
        assert enc[k].dtype == dt and enc[k].shape == shape, k
    assert enc["n_tokens"].tolist() == [5, 2 + 6]  # 開始タイル＋4マス / 2枚＋6マス
    assert enc["legal_offsets"].tolist() == [0, len(g.legal_moves()), len(g.legal_moves())]
    assert enc["globals"][:, :2].tolist() == [[0, 1], [1, 0]]
    ids = enc["legal_ids"]
    assert ((ids // 56) < enc["n_frontier"][0]).all()


def test_errors():
    g = cc.Game()
    with pytest.raises(ValueError):
        cc.encode([g], [0], 4)  # 5トークン
    cc.encode([g], [0], 5)
    with pytest.raises(ValueError):
        cc.encode([g], [8], 5)
    with pytest.raises(ValueError):
        cc.encode([g, g], [0], 5)
    rng = cc.Rng(1)
    while g.phase != cc.OVER:
        g.draw_random(rng)
        g.apply(cc.greedy_move(g, rng, 0.0))
    with pytest.raises(ValueError):
        cc.encode([g], [0], 200)


def test_threads_do_not_change_result():
    states = positions(trace_games()[:4], every=2)
    syms = [i % 8 for i in range(len(states))]
    a = cc.encode(states, syms, 224, threads=1)
    b = cc.encode(states, syms, 224, threads=8)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_version_names_and_fingerprint():
    assert cc.OBSERVATION_VERSION == 1
    tn, gn = cc.token_feature_names(), cc.global_feature_names()
    assert len(tn) == 88 and len(set(tn)) == 88
    assert len(gn) == 60 and len(set(gn)) == 60
    assert re.fullmatch(r"[0-9a-f]{16}", cc.OBSERVATION_FINGERPRINT)
    assert f"`{cc.OBSERVATION_FINGERPRINT}`" in DOC  # 資料に現在の値を書く
    # 資料の表の名前と添字
    assert tn[0] == "is_tile" and tn[2 + 4 * 3 + 2] == "edge3_road" and tn[18 + 6 * 2 + 5] == "edge2_complete"
    assert tn[42 + 4 * 7 + 3] == "half7_open_cities" and tn[75] == "mon_filled" and tn[81] == "last_placed"
    assert tn[82:88] == ["fit_rot0", "fit_rot1", "fit_rot2", "fit_rot3", "fit_tiles", "fit_types"]
    assert gn[:2] == ["phase_draw", "phase_move"] and gn[2 + 23] == "held23" and gn[26] == "remaining0"
    assert gn[50:] == ["deck", "my_turns", "opp_turns", "my_score", "opp_score", "my_projected", "opp_projected",
                       "my_supply", "opp_supply", "first_player"]
    for name in ("is_tile", "mon_present", "pennant", "deck", "first_player", "fit_tiles"):
        assert f"`{name}`" in DOC
