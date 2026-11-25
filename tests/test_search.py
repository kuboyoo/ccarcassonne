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
    assert (c.c_puct, c.fpu_reduction, c.pw_c, c.pw_alpha) == (1.5, 0.2, 1.0, 0.5)
    assert (c.dirichlet_total_alpha, c.dirichlet_epsilon) == pytest.approx((10.83, 0.25))
    assert c.root_expand_all is False and c.common_draws is True
    assert cc.SearchConfig(common_draws=False).common_draws is False
    c = cc.SearchConfig(slots=3, leaf_batch=2)
    assert (c.slots, c.leaf_batch) == (3, 2)
    for bad in (dict(slots=0), dict(leaf_batch=0), dict(token_multiple=0), dict(dirichlet_epsilon=1.5)):
        with pytest.raises(ValueError):
            cc.SearchSession(cc.SearchConfig(**bad))
    for mode in ("none", "search", "leaf"):
        assert cc.SearchConfig(sym_mode=mode).sym_mode == mode
    with pytest.raises(ValueError):
        cc.SearchConfig(sym_mode="random")
    with pytest.raises(ValueError):
        c.sym_mode = "Leaf"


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


@pytest.mark.parametrize("common", [True, False])
def test_root_stats_and_invariants(common):
    g = midgame(3)
    s = search(g, 300, leaf_batch=8, common_draws=common)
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

    一様な事前確率と FPU では、根の値が負のとき引き分けの手が未訪問の手より先に選ばれ続けるので、
    全部の手に届くまで探索数がいる（合法手 119 で約 2000）。
    """
    for g, values in r0:
        s = search(g, 2000)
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
    """
    err = {}
    for sims in (300, 100000):
        s = cc.SearchSession(cc.SearchConfig(slots=len(r1), leaf_batch=8))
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


@pytest.mark.parametrize("expand,common", [(False, True), (True, True), (False, False), (True, False)])
def test_deterministic_across_threads_and_slots(expand, common):
    games = [midgame(20 + i) for i in range(6)]

    def go(slots, order, threads):
        s = cc.SearchSession(cc.SearchConfig(slots=slots, threads=threads, leaf_batch=8, root_expand_all=expand,
                                             common_draws=common))
        for i, slot in enumerate(order):
            s.set_root(slot, games[i], 150 + 10 * i, True, 100 + i)
        run(s)
        return [stats_of(s, slot) for slot in order]

    a = go(6, list(range(6)), 1)
    assert go(6, list(range(6)), 4) == a
    assert go(9, [8, 0, 5, 2, 7, 3], 3) == a
    assert go(6, list(range(6)), 1) == a  # 同じ seed の2回目
    b = cc.SearchSession(cc.SearchConfig(slots=1, root_expand_all=expand, common_draws=common))
    b.set_root(0, games[0], 150, True, 101)  # seed が違う
    run(b)
    assert stats_of(b, 0)[1] != a[0][1]


def test_common_draws_changes_only_correlation():
    """真偽で木は変わる（引きの乱数が違う）が、根の訪問数の合計は同じ。"""
    g = midgame(5)
    a, b = (search(g, 300, root_expand_all=True, common_draws=c) for c in (True, False))
    assert root_stats(a, 0)["sims"] == root_stats(b, 0)["sims"] == 300
    assert root_stats(a, 0)["visits"].sum() == root_stats(b, 0)["visits"].sum() == 300
    assert stats_of(a, 0) != stats_of(b, 0)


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
    loss = best - picked_one_ply(spread_positions, 200, leaf_batch=32, **WIDE)  # virtual loss で少しずれる（実測 2 局面で 2 点）
    assert loss.min() >= 0 and loss.mean() <= 0.5, loss
    loss = best - picked_one_ply(spread_positions, 200, leaf_batch=1)  # 全展開なし: 取りこぼす（実測 平均 1.9 点）
    assert loss.mean() > 1, loss


def test_leaf_batch_agreement(spread_positions):
    a = picked_one_ply(spread_positions, 200, leaf_batch=1, **WIDE)
    b = picked_one_ply(spread_positions, 200, leaf_batch=32, **WIDE)
    assert np.mean(a == b) >= 0.75, (a, b)  # 実測 0.92


def test_leaf_batch_strength_similar():
    # 実測（208局）で leaf_batch 1 の得点率 0.69（common_draws 真）・0.63（偽）。大負けしないことだけを見る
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
