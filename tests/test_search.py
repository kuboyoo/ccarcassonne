"""木探索（docs/SEARCH.md §4）。決まった評価器（tests/search_helpers.py）で確かめる。"""

import numpy as np
import pytest
from search_helpers import (
    best_move,
    endgame_positions,
    fixed_eval,
    play_match,
    root_stats,
    run,
    search,
)

import ccarcassonne as cc

OBS_KEYS = ("tokens", "coords", "features", "n_tokens", "n_frontier", "globals", "legal_ids", "legal_offsets")


def midgame(seed, plies=30):
    rng = cc.Rng(seed)
    g = cc.Game()
    for _ in range(plies):
        g.draw_random(rng)
        g.apply(cc.greedy_move(g, rng, 0.3, 1.0))
    g.draw_random(rng)
    return g


def decisive(values):
    """勝つ手と勝たない手がある。"""
    v = set(values.values())
    return 1.0 in v and len(v) > 1


def spread(values):
    """最善と次善の差が 0.2 以上。"""
    v = sorted(set(values.values()), reverse=True)
    return len(v) > 1 and v[0] - v[1] >= 0.2


@pytest.fixture(scope="module")
def r0():
    return endgame_positions(0, 4, seed=1, keep=decisive)


@pytest.fixture(scope="module")
def r1():
    return endgame_positions(1, 5, seed=2, max_moves=40, keep=spread)


# ---- 束の形・状態の約束 -------------------------------------------------------------------


def test_config_defaults():
    c = cc.SearchConfig()
    assert (c.slots, c.leaf_batch, c.threads, c.token_multiple, c.sym_mode) == (1, 8, 0, 32, "search")
    assert (c.c_puct, c.fpu_reduction, c.vl_penalty, c.pw_c, c.pw_alpha) == (0.25, 0.2, 1.0, 1.0, 0.5)
    assert (c.dirichlet_total_alpha, c.dirichlet_epsilon) == pytest.approx((10.83, 0.25))
    assert c.root_expand_all is False and not hasattr(c, "common_draws") and not hasattr(c, "chance_backup")
    c = cc.SearchConfig(slots=3, leaf_batch=2)
    assert (c.slots, c.leaf_batch) == (3, 2)
    assert cc.SearchConfig(vl_penalty=0.0).vl_penalty == 0.0
    for bad in (dict(slots=0), dict(leaf_batch=0), dict(token_multiple=0), dict(dirichlet_epsilon=1.5),
                dict(vl_penalty=-0.1), dict(vl_penalty=float("nan")), dict(vl_penalty=float("inf"))):
        with pytest.raises(ValueError):
            cc.SearchSession(cc.SearchConfig(**bad))
    for mode in ("none", "search", "leaf"):
        assert cc.SearchConfig(sym_mode=mode).sym_mode == mode
    with pytest.raises(ValueError):
        cc.SearchConfig(sym_mode="random")
    with pytest.raises(ValueError):
        c.sym_mode = "Leaf"
    # 研究枠（docs/SEARCH.md §2「研究枠」）
    assert (c.draw_select, c.draw_impact_eps, c.exact_leaf) == ("sample", 0.05, False)
    for mode in ("sample", "prob", "impact"):
        assert cc.SearchConfig(draw_select=mode).draw_select == mode
    with pytest.raises(ValueError):
        cc.SearchConfig(draw_select="Prob")
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cc.SearchSession(cc.SearchConfig(draw_impact_eps=bad))


def test_first_collect_is_root_and_matches_encode():
    g = midgame(1)
    s = cc.SearchSession(cc.SearchConfig(slots=2, sym_mode="leaf", token_multiple=32))
    s.set_root(1, g, 10, False, 5)
    b = s.collect()
    for k in OBS_KEYS + ("phase", "sym", "slots"):
        assert k in b, k
    assert b["tokens"].shape[0] == 1 and b["tokens"].shape[1] % 32 == 0
    assert b["phase"].tolist() == [cc.AWAIT_MOVE] and b["slots"].tolist() == [1]
    assert b["phase"].dtype == np.uint8 and b["sym"].dtype == np.uint8 and b["slots"].dtype == np.int32
    ref = cc.encode([g], [int(b["sym"][0])], b["tokens"].shape[1])
    for k in OBS_KEYS:
        assert b[k].dtype == ref[k].dtype, k
        np.testing.assert_array_equal(b[k], ref[k], err_msg=k)
    with pytest.raises(RuntimeError):
        s.collect()  # apply の前
    with pytest.raises(RuntimeError):
        s.set_root(0, g, 10, False, 1)
    with pytest.raises(ValueError):
        s.apply(np.zeros(3, np.float32), np.zeros(1, np.float32))  # 長さが違う
    n = len(b["legal_ids"])
    with pytest.raises(ValueError):
        s.apply(np.full(n, 1.0 / n, np.float32), np.array([1.5], np.float32))  # 価値が範囲外
    assert s.apply(np.full(n, 1.0 / n, np.float32), np.zeros(1, np.float32)).tolist() == []
    with pytest.raises(RuntimeError):
        s.apply(np.zeros(0, np.float32), np.zeros(0, np.float32))  # collect の前


def test_set_root_validation():
    s = cc.SearchSession(cc.SearchConfig(slots=1))
    g = cc.Game()
    with pytest.raises(ValueError):
        s.set_root(0, g, 10, False, 1)  # AWAIT_DRAW
    g.draw_random(cc.Rng(1))
    for slot, sims in ((1, 10), (-1, 10), (0, 0)):
        with pytest.raises(ValueError):
            s.set_root(slot, g, sims, False, 1)


def test_empty_batch_when_no_slot_searches():
    s = cc.SearchSession(cc.SearchConfig(slots=3, token_multiple=32))
    assert s.all_done()
    b = s.collect()
    assert b["tokens"].shape == (0, 32, 88) and b["legal_offsets"].tolist() == [0]
    assert s.apply(np.zeros(0, np.float32), np.zeros(0, np.float32)).tolist() == []


def test_leaves_of_both_phases():
    g = midgame(2)
    s = cc.SearchSession(cc.SearchConfig(leaf_batch=16))
    s.set_root(0, g, 400, False, 3)
    phases = set()
    while not s.all_done():
        b = s.collect()
        off = b["legal_offsets"]
        for i, ph in enumerate(b["phase"].tolist()):
            phases.add(ph)
            assert (off[i + 1] > off[i]) == (ph == cc.AWAIT_MOVE)
            assert b["globals"][i, 0] == (ph == cc.AWAIT_DRAW)
        s.apply(*fixed_eval(b))
        s.check_tree(0)
    assert phases == {cc.AWAIT_DRAW, cc.AWAIT_MOVE}


# ---- 根の統計と不変条件 ---------------------------------------------------------------------


def test_root_stats_and_invariants():
    g = midgame(3)
    s = search(g, 300, leaf_batch=8)
    st = root_stats(s, 0)
    np.testing.assert_array_equal(st["moves"], g.legal_moves())
    n = len(st["moves"])
    assert st["moves"].dtype == np.uint32 and st["visits"].dtype == np.int32
    assert st["q"].dtype == np.float32 and st["priors"].dtype == np.float32
    assert len(st["visits"]) == len(st["q"]) == len(st["priors"]) == n
    assert st["sims"] == 300 and st["visits"].sum() == 300
    assert np.all(np.abs(st["q"]) <= 1) and -1 <= st["value"] <= 1 and -1 <= st["raw"] <= 1
    assert np.all(st["q"][st["visits"] == 0] == 0)
    np.testing.assert_allclose(st["priors"], 1.0 / n, rtol=1e-6)
    # 根の生の値は評価器の値
    p = g.projected_scores()
    assert st["raw"] == pytest.approx(np.tanh((p[g.player] - p[1 - g.player]) / 10), abs=1e-6)


def test_finished_slots_with_mixed_budgets():
    """探索数の違う slot・未設定の slot が混ざっても、終えた slot を set_root し直しながら回せる。"""
    budgets = {0: 50, 1: 200, 3: 10, 4: 1}
    s = cc.SearchSession(cc.SearchConfig(slots=6, leaf_batch=4, threads=3))
    positions = [midgame(10 + i) for i in range(12)]
    queue = list(positions)
    current = {}
    for slot in budgets:
        current[slot] = queue.pop()
        s.set_root(slot, current[slot], budgets[slot], False, slot)
    done = []
    while not s.all_done():
        b = s.collect()
        searching = set(current)
        assert set(b["slots"].tolist()) <= searching
        finished = s.apply(*fixed_eval(b))
        assert finished.dtype == np.int32 and finished.tolist() == sorted(finished.tolist())
        for slot in finished.tolist():
            assert slot in current
            s.check_tree(slot)
            assert s.simulations(slot) == budgets[slot] == s.root_visits(slot).sum()
            np.testing.assert_array_equal(s.root_moves(slot), current.pop(slot).legal_moves())
            done.append(slot)
            if queue:
                current[slot] = queue.pop()
                s.set_root(slot, current[slot], budgets[slot], False, len(done))
    assert len(done) == 12 and not current
    assert done.count(4) >= done.count(1)  # 探索数の少ない slot が多く回る
    assert s.collect()["tokens"].shape[0] == 0


def test_terminal_only_search_finishes_in_collect(r0):
    """最後の1手は葉を出さずに collect の中で終わり、次の apply が終えた slot として返す。"""
    g, _ = r0[0]
    s = cc.SearchSession(cc.SearchConfig(leaf_batch=4))
    s.set_root(0, g, 64, False, 1)
    s.apply(*fixed_eval(s.collect()))  # 根の評価
    b = s.collect()
    assert b["tokens"].shape[0] == 0
    assert s.apply(*fixed_eval(b)).tolist() == [0]
    assert s.simulations(0) == 64 and s.all_done()


# ---- 符号と最善手 ---------------------------------------------------------------------------


def test_last_move_sign(r0):
    """最後の1手: 勝つ手の Q は +1 で訪問が集まる。各手の Q は終局の厳密な値。

    一様な事前確率と FPU では、根の値が負のとき引き分けの手が未訪問の手より先に選ばれ続け、既定の c_puct では
    勝つ手に届かないので、根の全展開で全部の手を1回ずつ訪れる。
    """
    for g, values in r0:
        s = search(g, 2000, root_expand_all=True)
        st = root_stats(s, 0)
        for m, n, q in zip(st["moves"].tolist(), st["visits"].tolist(), st["q"].tolist()):
            if n:
                assert q == values[m]
        assert values[best_move(s, 0)] == 1
        win = np.array([values[m] == 1 for m in st["moves"].tolist()])
        assert st["visits"][win].sum() > 0.7 * 2000
        assert st["value"] > 0.6


def test_two_ply_sign_and_convergence(r1):
    """山札の残り1枚: 相手番の節点を通る。探索数を増やすと最善手に一致し、根の値が近づく。

    一様な事前確率では、負けの節点の Q が −1 へ寄って未訪問の手が後回しになるので収束は遅い（10万探索で誤差 0.1 未満）。
    相手番の節点の手まで届くよう探索の項を大きくする（既定の c_puct 0.25 では、相手の応手を見つけられない局面が残る）。
    """
    err = {}
    for sims in (300, 100000):
        s = cc.SearchSession(cc.SearchConfig(slots=len(r1), leaf_batch=8, c_puct=1.5))
        for i, (g, _) in enumerate(r1):
            s.set_root(i, g, sims, False, i)
        run(s)
        err[sims] = []
        for i, (g, values) in enumerate(r1):
            best = max(values.values())
            err[sims].append(abs(s.root_value(i) - best))
            if sims == 100000:
                s.check_tree(i)
                assert values[best_move(s, i)] == best
                st = root_stats(s, i)
                assert abs(st["q"][int(np.argmax(st["visits"]))] - best) < 0.1
    assert np.mean(err[100000]) < 0.5 * np.mean(err[300]), err
    assert max(err[100000]) < 0.1, err


def test_r2_endgame_best_move():
    (g, values), = endgame_positions(2, 1, seed=5, max_moves=12)
    best = max(values.values())
    s = search(g, 4000, leaf_batch=8)
    assert values[best_move(s, 0)] >= best - 0.15
    assert abs(s.root_value(0) - best) < 0.3


# ---- 決定性・sym・雑音 ------------------------------------------------------------------------


def stats_of(session, slot):
    st = root_stats(session, slot)
    return [st["moves"].tobytes(), st["visits"].tobytes(), st["q"].tobytes(), st["priors"].tobytes(),
            float(st["value"]), float(st["raw"]), st["sims"]]


RESEARCH = [{}, dict(draw_select="prob"), dict(draw_select="impact"), dict(exact_leaf=True)]


@pytest.mark.parametrize("research", RESEARCH)
@pytest.mark.parametrize("expand", [False, True])
def test_deterministic_across_threads_and_slots(expand, research):
    games = [midgame(20 + i) for i in range(4)] + [p[0] for r in (1, 2) for p in endgame_positions(r, 1, seed=r)]

    def go(slots, order, threads):
        s = cc.SearchSession(cc.SearchConfig(slots=slots, threads=threads, leaf_batch=8, root_expand_all=expand,
                                             **research))
        for i, slot in enumerate(order):
            s.set_root(slot, games[i], 150 + 10 * i, True, 100 + i)
        run(s, check=True, slots=order)
        return [stats_of(s, slot) for slot in order]

    a = go(6, list(range(6)), 1)
    assert go(6, list(range(6)), 4) == a
    assert go(9, [8, 0, 5, 2, 7, 3], 3) == a
    assert go(6, list(range(6)), 1) == a  # 同じ seed の2回目
    b = cc.SearchSession(cc.SearchConfig(slots=1, root_expand_all=expand, **research))
    b.set_root(0, games[0], 150, True, 101)  # seed が違う
    run(b)
    assert stats_of(b, 0)[1] != a[0][1]


# ---- virtual loss の罰 vl_penalty（docs/SEARCH.md §2 の 1） ----------------------------------------------


def test_vl_penalty_has_no_effect_with_leaf_batch_1():
    g = midgame(5)
    a = stats_of(search(g, 300, leaf_batch=1, noise=True), 0)
    for p in (0.0, 0.25, 3.0):
        assert stats_of(search(g, 300, leaf_batch=1, noise=True, vl_penalty=p), 0) == a


@pytest.mark.parametrize("penalty", [0.0, 0.25])
def test_vl_penalty_keeps_invariants_and_determinism(penalty):
    games = [midgame(60 + i) for i in range(4)]

    def go():
        s = cc.SearchSession(cc.SearchConfig(slots=4, threads=2, leaf_batch=8, vl_penalty=penalty))
        for i, g in enumerate(games):
            s.set_root(i, g, 300, True, 7 + i)
        run(s, check=True, slots=range(4))  # check_tree: 訪問数 = 子の訪問数の合計 + 1、virtual loss が残らない
        for i in range(4):
            assert s.simulations(i) == 300 and s.root_visits(i).sum() == 300
        return [stats_of(s, i) for i in range(4)]

    a = go()
    assert go() == a
    s = cc.SearchSession(cc.SearchConfig(slots=4, threads=2, leaf_batch=8))
    for i, g in enumerate(games):
        s.set_root(i, g, 300, True, 7 + i)
    run(s)
    assert [stats_of(s, i) for i in range(4)] != a  # 罰の大きさで木が変わる


def top_share(penalty, games, sims=200, leaf_batch=8):
    """根の全展開のあとの探索のうち、最多訪問の手に配られた割合（局面の平均）。"""
    s = cc.SearchSession(cc.SearchConfig(slots=len(games), leaf_batch=leaf_batch, vl_penalty=penalty,
                                         root_expand_all=True))
    for i, g in enumerate(games):
        s.set_root(i, g, sims, False, i)
    run(s)
    shares = []
    for i, g in enumerate(games):
        v = s.root_visits(i)
        shares.append((v.max() - 1) / (v.sum() - len(v)))
    return float(np.mean(shares))


def test_small_vl_penalty_concentrates_visits():
    """罰が小さいほど最多の手へ訪問が集まる（以前の形の「collect 1回につき1回」の張り付きが解ける向き）。"""
    games = [midgame(80 + i, plies=8 + 2 * i) for i in range(16)]
    hi, lo = top_share(1.0, games), top_share(0.0, games)
    assert lo >= hi + 0.15, (lo, hi)  # 実測 1.0 で 0.226、0 で 0.525（leaf_batch 1 は 0.566）


def test_sym_mode_does_not_change_search():
    g = midgame(4)
    a = search(g, 300, sym_mode="none")
    for mode in ("search", "leaf"):
        assert stats_of(search(g, 300, sym_mode=mode), 0) == stats_of(a, 0)


def collect_syms(mode, game, seed, sims=60):
    """1回の探索の全部の葉の sym（集めた順）。"""
    s = cc.SearchSession(cc.SearchConfig(sym_mode=mode, leaf_batch=4))
    s.set_root(0, game, sims, False, seed)
    syms = []
    while not s.all_done():
        b = s.collect()
        syms += b["sym"].tolist()
        s.apply(*fixed_eval(b))
    return syms


def test_sym_mode_assigns_syms():
    """none は常に 0、search は1回の探索の全部の葉で同じ（set_root し直すと変わりうる）、leaf は葉ごとに変わる。"""
    g = midgame(5)
    assert set(collect_syms("none", g, 1)) == {0}
    per_search = set()
    for seed in range(20):
        syms = collect_syms("search", g, seed)
        assert len(syms) > 1 and len(set(syms)) == 1
        per_search.add(syms[0])
    assert len(per_search) >= 4
    assert len(set(collect_syms("leaf", g, 1))) >= 4
    assert collect_syms("search", g, 7) == collect_syms("search", g, 7)  # 決定的


def sym_xy(x, y, sym):
    for _ in range(sym & 3):
        x, y = y, -x
    return (-x, y) if sym & 4 else (x, y)


def test_priors_map_to_moves_under_sym():
    """sym つきの葉: legal_ids は sym をかけた添字で gen_moves の順。priors は辺（gen_moves の順）へそのまま対応する。"""
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(40):
        g = midgame(30 + seed % 5)
        s = cc.SearchSession(cc.SearchConfig(sym_mode="leaf"))
        s.set_root(0, g, 1, False, seed)
        b = s.collect()
        sym = int(b["sym"][0])
        seen.add(sym)
        moves = g.legal_moves().tolist()
        ids = b["legal_ids"].tolist()
        assert len(ids) == len(moves)
        # 添字を独立に求める: sym をかけた手のセルを、frontier のトークンの座標から探す
        tiles = g.tiles()
        xs, ys = zip(*(sym_xy(int(x), int(y), sym) for x, y in tiles[:, :2]))
        cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
        nf = int(b["n_frontier"][0])
        coords = [tuple(c) for c in b["coords"][0, :nf].tolist()]
        for m, i in zip(moves, ids):
            x, y, rot, slot = cc.unpack_move(cc.transform_move(m, g.cur_type, sym))
            f = coords.index((x - cx, y - cy))
            assert i == f * 56 + rot * 14 + slot
        p = rng.random(len(ids)).astype(np.float32)
        p /= p.sum()
        s.apply(p, np.zeros(1, np.float32))
        np.testing.assert_array_equal(s.root_moves(0), g.legal_moves())
        np.testing.assert_array_equal(s.root_priors(0), p)
    assert len(seen) >= 6


def test_dirichlet_noise():
    g = midgame(5)
    off = search(g, 200, noise=False, seed=7)
    on = search(g, 200, noise=True, seed=7)
    n = len(g.legal_moves())
    np.testing.assert_allclose(off.root_priors(0), 1.0 / n, rtol=1e-6)
    np.testing.assert_array_equal(on.root_priors(0), off.root_priors(0))  # 雑音を足す前
    assert not np.array_equal(on.root_visits(0), off.root_visits(0))
    # 雑音の濃度は合計で決まる: 合計を大きくすると一様に近づき、訪問は雑音なしに近づく
    flat = search(g, 200, noise=True, seed=7, dirichlet_total_alpha=1e6)
    d_on = np.abs(on.root_visits(0) - off.root_visits(0)).sum()
    d_flat = np.abs(flat.root_visits(0) - off.root_visits(0)).sum()
    assert d_flat < d_on


# ---- 木の統計（診断用） ---------------------------------------------------------------------------


TREE_KEYS = ("root_children", "root_child_max", "depth_nodes", "depth_edges", "depth_visits", "depth_children")


def test_tree_stats_before_root_evaluation_is_empty():
    s = cc.SearchSession(cc.SearchConfig())
    s.set_root(0, midgame(3), 50, False, 1)
    t = s.tree_stats(0)
    assert set(t) == set(TREE_KEYS) and all(len(t[k]) == 0 for k in TREE_KEYS)


@pytest.mark.parametrize("expand", [False, True])
def test_tree_stats_consistency(expand):
    g = midgame(4)
    cfg = cc.SearchConfig(root_expand_all=expand)
    s = search(g, 600, root_expand_all=expand)
    t = s.tree_stats(0)
    assert t["root_children"].dtype == t["root_child_max"].dtype == np.int32
    assert all(t[k].dtype == np.int64 for k in TREE_KEYS[2:])
    visits = s.root_visits(0)
    assert len(t["root_children"]) == len(t["root_child_max"]) == len(visits)
    D = len(t["depth_nodes"])
    assert D >= 3 and all(len(t[k]) == D for k in TREE_KEYS[2:])
    assert t["depth_nodes"][0] == 1 and np.all(t["depth_nodes"] >= 1)
    assert t["root_children"].sum() == t["depth_nodes"][1]
    np.testing.assert_array_equal(t["depth_children"][:-1], t["depth_nodes"][1:])
    assert t["depth_children"][-1] == 0
    assert t["depth_visits"][0] == visits.sum() == 600
    assert t["depth_edges"][0] == np.count_nonzero(visits)
    assert np.all(t["depth_edges"] <= t["depth_visits"])
    # 子の数は progressive widening の上限と置ける種類の数以下。最多の子の訪問数は辺の訪問数より少ない
    for m, n, c, cmax in zip(s.root_moves(0).tolist(), visits.tolist(), t["root_children"].tolist(),
                             t["root_child_max"].tolist()):
        after = g.copy()
        after.apply_trusted(m)
        if after.phase == cc.OVER:
            assert c == 0 == cmax
            continue
        types, _ = after.chance_outcomes()
        assert c <= min(np.ceil(cfg.pw_c * n**cfg.pw_alpha), len(types))
        assert (c == 0) == (cmax == 0) and cmax <= max(n - 1, 0)


def test_tree_stats_does_not_change_search():
    g = midgame(5)
    plain = search(g, 300)
    s = cc.SearchSession(cc.SearchConfig())
    s.set_root(0, g, 300, False, 1)
    while not s.all_done():
        s.apply(*fixed_eval(s.collect()))
        s.tree_stats(0)
    for k, v in root_stats(plain, 0).items():
        np.testing.assert_array_equal(v, root_stats(s, 0)[k])
    for k in TREE_KEYS:
        np.testing.assert_array_equal(plain.tree_stats(0)[k], s.tree_stats(0)[k])


@pytest.mark.parametrize("seed", [6, 8])
def test_tree_depth_grows_with_simulations(seed):
    g = midgame(seed)
    depths = [len(search(g, n, root_expand_all=True).tree_stats(0)["depth_nodes"]) for n in (100, 400, 1600)]
    assert depths == sorted(depths) and depths[-1] > depths[0]


# ---- 根の全展開 --------------------------------------------------------------------------------


def test_root_expand_all_visits_every_move():
    g = midgame(6)
    n = len(g.legal_moves())
    s = cc.SearchSession(cc.SearchConfig(leaf_batch=4, root_expand_all=True))
    s.set_root(0, g, 200, False, 1)
    s.apply(*fixed_eval(s.collect()))  # 根の評価
    b = s.collect()  # 全展開: leaf_batch を超えて全合法手（置いた直後の葉）
    assert b["tokens"].shape[0] == n > 4 and set(b["phase"].tolist()) == {cc.AWAIT_DRAW}
    s.apply(*fixed_eval(b))
    s.check_tree(0)
    assert np.all(s.root_visits(0) == 1)
    run(s)
    s.check_tree(0)
    st = root_stats(s, 0)
    assert st["visits"].min() >= 1 and st["sims"] == 200 == st["visits"].sum()


def test_root_expand_all_exceeds_simulations():
    g = midgame(7)
    n = len(g.legal_moves())
    assert n > 5
    s = search(g, 5, root_expand_all=True)
    st = root_stats(s, 0)
    assert np.all(st["visits"] == 1) and st["sims"] == n
    # 各手の Q は置いた直後の評価（1手読みの得点差の tanh）
    np.testing.assert_allclose(st["q"], [np.tanh(one_ply(g, m) / 10) for m in st["moves"].tolist()], atol=1e-6)


def test_root_expand_all_terminal_moves(r0):
    """最後の1手: 全部の手が終局。全展開は collect の中で終わり、各手の Q が厳密な値。"""
    g, values = r0[0]
    s = cc.SearchSession(cc.SearchConfig(leaf_batch=4, root_expand_all=True))
    s.set_root(0, g, 1, False, 1)
    s.apply(*fixed_eval(s.collect()))
    b = s.collect()
    assert b["tokens"].shape[0] == 0
    assert s.apply(*fixed_eval(b)).tolist() == [0]
    s.check_tree(0)
    st = root_stats(s, 0)
    assert st["sims"] == len(values) and np.all(st["visits"] == 1)
    assert st["q"].tolist() == [values[m] for m in st["moves"].tolist()]


def test_root_expand_all_mixed_slots():
    """全展開の slot と探索数の違う slot が混ざっても、それぞれ終えて不変条件を保つ。"""
    games = [midgame(50 + i) for i in range(4)]
    s = cc.SearchSession(cc.SearchConfig(slots=4, leaf_batch=3, threads=2, root_expand_all=True))
    budgets = [3, 300, 1, 80]
    for i, g in enumerate(games):
        s.set_root(i, g, budgets[i], True, i)
    run(s, check=True, slots=range(4))
    for i, g in enumerate(games):
        n = len(g.legal_moves())
        assert s.simulations(i) == max(budgets[i], n) == s.root_visits(i).sum()
        assert s.root_visits(i).min() >= 1


# ---- 確率節点の逆戻し（docs/SEARCH.md §2 の 4） ----------------------------------------


def value_of(g):
    """決まった評価器の価値（g の手番から見た値）。"""
    p = g.projected_scores()
    return float(np.float32(np.tanh((p[g.player] - p[1 - g.player]) / 10)))


@pytest.mark.parametrize("leaf_batch", [1, 8])
def test_prob_backup_invariants_and_determinism(leaf_batch):
    games = [midgame(70 + i) for i in range(4)]

    def go():
        s = cc.SearchSession(cc.SearchConfig(slots=4, threads=2, leaf_batch=leaf_batch))
        for i, g in enumerate(games):
            s.set_root(i, g, 300, True, 3 + i)
        run(s, check=True, slots=range(4))  # check_tree: 不変条件と辺の式
        for i in range(4):
            st = root_stats(s, i)
            assert st["sims"] == 300 == st["visits"].sum()
            assert np.all(np.isfinite(st["q"])) and np.all(np.abs(st["q"]) <= 1)
            assert np.isfinite(st["value"]) and abs(st["value"]) <= 1
        return [stats_of(s, i) for i in range(4)]

    assert go() == go()


def test_root_value_is_visit_average_of_edge_values():
    """根の値 = (根の評価 + Σ N_e · Q_e) / (1 + Σ N_e)。決定節点は辺の今の値の訪問数での平均。"""
    s = search(midgame(9), 400)
    st = root_stats(s, 0)
    expect = (st["raw"] + np.dot(st["visits"], st["q"].astype(np.float64))) / (1 + st["visits"].sum())
    assert st["value"] == pytest.approx(expect, abs=1e-4)


def test_prob_backup_hand_computed(r1):
    """山札の残り1枚（引く種類が1つで P = 1）: 根の全展開＋1探索で、2回訪れた辺の Q は子の評価そのもの。"""
    for g, _ in r1:
        n = len(g.legal_moves())
        s = search(g, n + 1, leaf_batch=1, root_expand_all=True)
        st = root_stats(s, 0)
        (k,), = np.nonzero(st["visits"] == 2)
        assert np.all(np.delete(st["visits"], k) == 1)
        after = g.copy()
        after.apply(int(st["moves"][k]))
        (t,), _ = after.chance_outcomes()
        child = after.copy()
        child.draw(int(t))
        assert st["q"][k] == pytest.approx(-value_of(child), abs=1e-5)
        # 他の辺は最初の評価だけ
        for j, m in enumerate(st["moves"].tolist()):
            if j != k:
                c = g.copy()
                c.apply(m)
                assert st["q"][j] == pytest.approx(-value_of(c), abs=1e-4)


def test_prob_backup_near_exact_endgame_value():
    """山札の残り2枚: 根の値の厳密値（期待値つき最大最小）からの誤差の平均が 0.08 以下（12局面 × 3 seed）。"""
    positions = endgame_positions(2, 12, seed=102, max_moves=14)
    err = []
    for seed in range(3):
        s = cc.SearchSession(cc.SearchConfig(slots=len(positions), c_puct=1.5, root_expand_all=True))
        for i, (g, _) in enumerate(positions):
            s.set_root(i, g, 1000, False, 10 * seed + i)
        run(s)
        err += [abs(s.root_value(i) - max(v.values())) for i, (_, v) in enumerate(positions)]
    # 実測 0.0745（以前の訪問数での平均は 0.0862。docs/SEARCH.md §4）
    assert np.mean(err) <= 0.08, err


def test_prob_backup_agrees_across_seeds():
    """中盤40局面: seed を変えたときに同じ手（最多訪問）を選ぶ割合が 0.85 以上（3 seed の組の平均）。"""
    games = [midgame(200 + i, plies=10 + i) for i in range(40)]
    picks = []
    for seed in (1, 2, 3):
        s = cc.SearchSession(cc.SearchConfig(slots=len(games), root_expand_all=True))
        for i, g in enumerate(games):
            s.set_root(i, g, 200, False, 1000 * seed + i)
        run(s)
        picks.append([best_move(s, i) for i in range(len(games))])
    p = np.array(picks)
    agree = np.mean([(p[a] == p[b]).mean() for a, b in ((0, 1), (0, 2), (1, 2))])
    assert agree >= 0.85, agree  # 実測 0.883（以前の訪問数での平均は 0.767。docs/SEARCH.md §4）


# ---- 研究枠（docs/SEARCH.md §2「研究枠」）。子ごとの訪問数は tests/native/selfcheck.cpp で見る -------------------


@pytest.mark.parametrize("mode", ["prob", "impact"])
def test_draw_select_invariants_and_determinism(mode):
    games = [midgame(70 + i) for i in range(4)]

    def go(**config):
        s = cc.SearchSession(cc.SearchConfig(slots=4, threads=2, leaf_batch=8, **config))
        for i, g in enumerate(games):
            s.set_root(i, g, 400, True, 3 + i)
        run(s, check=True, slots=range(4))
        for i in range(4):
            assert s.simulations(i) == 400 == s.root_visits(i).sum()
        return [stats_of(s, i) for i in range(4)], [s.tree_stats(i)["depth_visits"].tolist() for i in range(4)]

    a = go(draw_select=mode)
    assert go(draw_select=mode) == a
    assert go() != a  # 引きの選び方で木が変わる


ENDGAME_ERR = 0.1  # 実測 "prob" 0.091・"impact" 0.086（4000探索。docs/SEARCH.md §4）


@pytest.mark.parametrize("mode", ["prob", "impact"])
def test_draw_select_converges_on_endgame(mode):
    """山札の残り2枚: 探索数を増やすと根の値が厳密値（期待値つき最大最小）へ近づく。"""
    positions = endgame_positions(2, 12, seed=102, max_moves=14)
    err = {}
    for sims in (300, 4000):
        s = cc.SearchSession(cc.SearchConfig(slots=len(positions), c_puct=1.5, root_expand_all=True, draw_select=mode))
        for i, (g, _) in enumerate(positions):
            s.set_root(i, g, sims, False, i)
        run(s, check=True, slots=range(len(positions)))
        err[sims] = np.mean([abs(s.root_value(i) - max(v.values())) for i, (_, v) in enumerate(positions)])
    assert err[4000] < err[300] and err[4000] <= ENDGAME_ERR, err



def counting(evaluate=fixed_eval):
    """評価器を包み、評価した葉の (phase, 山札の枚数) を数える。"""
    seen = []

    def ev(batch):
        g = batch["globals"]
        seen.extend(zip(g[:, 0].tolist(), g[:, 50].tolist()))  # phase_draw・deck
        return evaluate(batch)

    return ev, seen


@pytest.mark.parametrize("expand", [False, True])
def test_exact_leaf_last_tile_needs_no_evaluation(r1, expand):
    """山札の残り1枚: 根の評価のほかに葉を出さず、各手の Q は素朴な全列挙の厳密値。"""
    for g, values in r1:
        ev, seen = counting()
        s = search(g, 300, evaluate=ev, exact_leaf=True, root_expand_all=expand)
        assert seen == [(0, 1)]  # 根（AWAIT_MOVE、山札1枚）だけ
        st = root_stats(s, 0)
        assert st["sims"] == 300 == st["visits"].sum()
        for m, n, q in zip(st["moves"].tolist(), st["visits"].tolist(), st["q"].tolist()):
            if n:
                assert q == values[m]
        assert s.tree_stats(0)["depth_children"][0] == 0  # 子を作らない
    # 切ると網に聞く
    ev, seen = counting()
    search(r1[0][0], 300, evaluate=ev)
    assert (1, 1) in seen


def test_exact_leaf_endgame_two_tiles():
    """山札の残り2枚: 「置いた直後で山札1枚」の葉を網に聞かず、根の値が厳密値へ近づく。"""
    positions = endgame_positions(2, 12, seed=102, max_moves=14)
    err = {}
    for exact in (False, True):
        ev, seen = counting()
        s = cc.SearchSession(cc.SearchConfig(slots=len(positions), c_puct=1.5, root_expand_all=True, exact_leaf=exact))
        for i, (g, _) in enumerate(positions):
            s.set_root(i, g, 1000, False, i)
        run(s, ev, check=True, slots=range(len(positions)))
        assert ((1, 1) in seen) != exact
        err[exact] = np.mean([abs(s.root_value(i) - max(v.values())) for i, (_, v) in enumerate(positions)])
    assert err[True] < err[False], err


@pytest.mark.parametrize("research", RESEARCH[1:])
def test_research_full_game(research):
    """1局を最後まで探索して指しても check_tree が空（leaf_batch 8、2 slot、2スレッド）。"""
    rng = cc.Rng(9)
    games = [cc.Game(), cc.Game()]
    s = cc.SearchSession(cc.SearchConfig(slots=2, threads=2, leaf_batch=8, root_expand_all=True, **research))
    while any(g.phase != cc.OVER for g in games):
        live = []
        for i, g in enumerate(games):
            if g.phase == cc.AWAIT_DRAW:
                g.draw_random(rng)
            if g.phase == cc.AWAIT_MOVE:
                s.set_root(i, g, 60, True, rng.below(1 << 30))
                live.append(i)
        run(s, check=True, slots=live)
        for i in live:
            assert s.simulations(i) == s.root_visits(i).sum()
            games[i].apply(best_move(s, i))


# ---- 根の選択・葉の束の大きさ・強さ --------------------------------------------------------------
# 一様な事前確率では、既定の FPU だと根の手を取りこぼす（docs/SEARCH.md §4「決まった評価器の強さ」）。
# 根の全展開（FPU は既定のまま）で比べる。

WIDE = dict(root_expand_all=True)


def one_ply(g, m):
    c = g.copy()
    c.apply(m)
    p = c.projected_scores()
    return p[g.player] - p[1 - g.player]


@pytest.fixture(scope="module")
def spread_positions():
    return [midgame(40 + i, plies=8 + 2 * i) for i in range(24)]


def picked_one_ply(games, sims, **config):
    s = cc.SearchSession(cc.SearchConfig(slots=len(games), **config))
    for i, g in enumerate(games):
        s.set_root(i, g, sims, False, i)
    run(s)
    return np.array([one_ply(g, best_move(s, i)) for i, g in enumerate(games)])


def test_root_choice_does_not_miss_one_ply_best(spread_positions):
    best = np.array([max(one_ply(g, m) for m in g.legal_moves().tolist()) for g in spread_positions])
    loss = best - picked_one_ply(spread_positions, 200, leaf_batch=1, **WIDE)
    assert np.all(loss == 0), loss
    loss = best - picked_one_ply(spread_positions, 200, leaf_batch=32, **WIDE)  # virtual loss で少しずれる（実測 5 局面で最大 3 点、平均 0.375 点）
    assert loss.min() >= 0 and loss.mean() <= 0.5, loss
    loss = best - picked_one_ply(spread_positions, 200, leaf_batch=1)  # 全展開なし: 取りこぼす（実測 平均 3.0 点）
    assert loss.mean() > 1, loss


def test_leaf_batch_agreement(spread_positions):
    a = picked_one_ply(spread_positions, 200, leaf_batch=1, **WIDE)
    b = picked_one_ply(spread_positions, 200, leaf_batch=32, **WIDE)
    assert np.mean(a == b) >= 0.75, (a, b)  # 実測 0.79


def test_leaf_batch_strength_similar():
    # 実測（208局）で leaf_batch 1 の得点率 0.63。大負けしないことだけを見る
    w, d, l = play_match(16, seed=3, players=[dict(leaf_batch=1, **WIDE), dict(leaf_batch=32, **WIDE)], simulations=200)
    assert 2 <= w + d / 2 <= 14, (w, d, l)


def test_search_beats_random():
    w, d, l = play_match(8, seed=1, players=[dict(leaf_batch=8), "random"], simulations=64)
    assert w >= 7, (w, d, l)


# ---- メモリ ------------------------------------------------------------------------------------


def rss_kb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError


def test_rss_does_not_grow_with_games():
    slots = 64
    s = cc.SearchSession(cc.SearchConfig(slots=slots, leaf_batch=8))
    rng = cc.Rng(9)
    games = [cc.Game() for _ in range(slots)]
    played = 0
    marks = []

    def start(i):
        g = games[i]
        g.draw_random(rng)
        s.set_root(i, g, 8, True, rng.below(1 << 30))

    for i in range(slots):
        start(i)
    while played < 384:
        for i in s.apply(*fixed_eval(s.collect())).tolist():
            g = games[i]
            g.apply(best_move(s, i))
            if g.phase == cc.OVER:
                played += 1
                if played % 96 == 0:
                    marks.append(rss_kb())
                games[i] = g = cc.Game()
            start(i)
    assert marks[-1] - marks[1] < 4096, marks  # 2本目の印の後は増え続けない（4 MB 未満）
