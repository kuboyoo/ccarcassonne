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
