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
