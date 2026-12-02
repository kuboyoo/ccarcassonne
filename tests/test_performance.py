"""Python binding 経由の速さ（DESIGN §6-6）。通常のテストから外す（pytest -m performance）。"""

import time

import pytest

import ccarcassonne as cc

pytestmark = pytest.mark.performance


def test_python_playout_speed():
    rng = cc.Rng(1)
    games = moves = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.0:
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            legal = g.legal_moves()
            g.apply_trusted(int(legal[rng.below(len(legal))]))
            moves += 1
        games += 1
    dt = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(20000):
        g.copy()
    copy_us = (time.perf_counter() - t0) / 20000 * 1e6
    print(f"\npython playout: {games / dt:.0f} games/s, {moves / dt:.0f} moves/s, copy {copy_us:.2f} us")
    assert games > 0


def _midgame_states(n: int) -> list:
    """中盤（30手目）の局面を n 個。"""
    rng = cc.Rng(3)
    out = []
    while len(out) < n:
        g = cc.Game()
        for _ in range(30):
            g.draw_random(rng)
            g.apply(cc.greedy_move(g, rng, 0.3))
        g.draw_random(rng)
        out.append(g)
    return out


def _rate(fn, items: int) -> float:
    fn()
    reps = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.0:
        fn()
        reps += 1
    return reps * items / (time.perf_counter() - t0)


def test_encode_speed():
    states = _midgame_states(1024)
    syms = [i % 8 for i in range(len(states))]
    one = _rate(lambda: cc.encode(states, syms, 128, threads=1), len(states))
    full = _rate(lambda: cc.encode(states, syms, 128, threads=0), len(states))
    print(f"\nencode (mid-game, T=128): {one:.0f} positions/s (1 thread), {full:.0f} positions/s (all threads)")


def test_encode_positions_speed():
    b = cc.play_greedy_games(256, seed=1, epsilon=0.1, threads=0)
    go = b["game_offsets"]
    gi = list(range(256)) * 4
    ply = [int(go[i + 1] - go[i]) // 2 for i in gi]
    phase = [cc.AWAIT_MOVE] * len(gi)
    syms = [i % 8 for i in range(len(gi))]
    one = _rate(lambda: cc.encode_positions(b, gi, ply, phase, syms, 128, threads=1), len(gi))
    full = _rate(lambda: cc.encode_positions(b, gi, ply, phase, syms, 128, threads=0), len(gi))
    print(f"\nencode_positions (mid-game): {one:.0f} positions/s (1 thread), {full:.0f} positions/s (all threads)")


def test_play_greedy_games_speed():
    one = _rate(lambda: cc.play_greedy_games(64, seed=1, epsilon=0.0, threads=1), 64)
    full = _rate(lambda: cc.play_greedy_games(512, seed=1, epsilon=0.0, threads=0), 512)
    print(f"\nplay_greedy_games: {one:.0f} games/s (1 thread), {full:.0f} games/s (all threads)")


def _rss_kb() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError


def test_search_speed():
    """docs/SEARCH.md §5: 決まった評価器（numpy）で collect＋apply の 探索/秒（葉の符号化を含む）と 1 slot あたりのメモリ。"""
    from search_helpers import fixed_eval

    slots, sims = 256, 800
    roots = _midgame_states(slots)
    for threads in (1, 8, 0):
        before = _rss_kb()
        s = cc.SearchSession(cc.SearchConfig(slots=slots, leaf_batch=8, threads=threads))
        done = 0
        t_eval = 0.0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            for i, g in enumerate(roots):
                s.set_root(i, g, sims, True, done + i)
            while not s.all_done():
                b = s.collect()
                t1 = time.perf_counter()
                p, v = fixed_eval(b)
                t_eval += time.perf_counter() - t1
                s.apply(p, v)
            done += slots * sims
        dt = time.perf_counter() - t0
        rss = (_rss_kb() - before) / slots
        print(f"\nsearch (mid-game, {slots} slots x {sims} sims, leaf_batch 8, threads {threads}): "
              f"{done / dt:.0f} simulations/s ({done / (dt - t_eval):.0f} without the numpy evaluator), "
              f"RSS +{rss:.0f} KB/slot")
        del s


def test_solver_speed():
    """docs/SOLVER.md「採用の前に測ること」の軽い版（公式の貪欲法の対局の終盤、r ≤ 3 で r ごとに40局面、上限3秒）。
    詳しくは bench/solver_endgame.py。"""
    import numpy as np

    rng = cc.Rng(5)
    positions = {r: [] for r in (1, 2, 3)}
    while min(len(v) for v in positions.values()) < 40:
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            r = sum(g.remaining)
            if r in positions and len(positions[r]) < 40:
                positions[r].append(g.copy())
            g.apply(cc.greedy_move(g, rng, 0.05, 2.5))
    for r, ps in positions.items():
        for exact in (False, True):
            for threads in (1, 0):
                ms = [cc.solve(g, 3000, threads, exact=exact, score_diff=False)["elapsed_ms"] for g in ps]
                print(f"\nsolve r={r} {'win' if exact else 'proof'} threads={threads}: "
                      f"median {np.median(ms):.1f} ms, 90% {np.percentile(ms, 90):.1f} ms, max {max(ms):.1f} ms")


def test_linear_eval_speed():
    states = _midgame_states(256)
    w = [[1, 1, 1, 1, 1, 1, 0, 0], [-1, -1, -1, -1, -1, -1, 0, 0]]
    pb = _rate(lambda: [g.projected_breakdown() for g in states], len(states))
    ps = _rate(lambda: [g.projected_scores() for g in states], len(states))
    one = _rate(lambda: [cc.best_move_by(g, w) for g in states], len(states))
    batch = _rate(lambda: cc.best_move_by_batch(states, w, threads=1), len(states))
    po = _rate(lambda: cc.random_playouts(states[0], 1000, seed=1, threads=1), 1000)
    print(f"\nprojected_breakdown {1e6 / pb:.2f} us/call, projected_scores {1e6 / ps:.2f} us/call (python), "
          f"best_move_by {1e6 / one:.1f} us/call, best_move_by_batch(threads=1) {1e6 / batch:.1f} us/position, "
          f"random_playouts(threads=1) {po:.0f} playouts/s")
    assert pb > 0 and one > 0
