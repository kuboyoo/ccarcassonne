"""終局の採点の内訳と線形の評価による1手読み・乱択のプレイアウト（docs/DESIGN.md §5・§7）。"""

import numpy as np
import pytest
from naive import CITY, FIELD, MONASTERY, ROAD, Board, piece_at
from test_scenes import (
    BENT_ROAD,
    CHAPEL,
    CITY_LEFT_RIGHT,
    CITY_NARROW_SHIELD,
    CITY_TOP,
    MON,
    STRAIGHT_ROAD,
    E,
    N,
    field,
    play,
)

import ccarcassonne as cc

# 確定得点＋内訳 [0]〜[4] の差 = projected_scores の差
W_PROJ = [[1, 1, 1, 1, 1, 1, 0, 0], [-1, -1, -1, -1, -1, -1, 0, 0]]


def naive_breakdown(g: cc.Game) -> list[list[int]]:
    """テスト側の独立実装（盤全体の Union-Find）で内訳を求める。"""
    out = [[0] * 6 for _ in range(2)]
    if g.phase == cc.OVER:
        return out
    b = Board(g.tiles().tolist())
    counts: dict = {}
    for pl, x, y, slot in g.meeples().tolist():
        root = b.find((x, y, piece_at(b.board[(x, y)], slot)))
        counts.setdefault(root, [0, 0])[pl] += 1
    for root, m in counts.items():
        won = [m[0] >= m[1], m[1] >= m[0]]
        k = b.kind(root)
        assert not b.complete(root)
        if k == CITY:
            items = {0: b.tile_count(root), 1: b.pennants(root)}
        elif k == ROAD:
            items = {2: b.tile_count(root)}
        elif k == MONASTERY:
            items = {3: b.end_points(root, False)}
        else:
            assert k == FIELD
            done = sum(b.open_edges(c) == 0 for c in b.adjacent_cities(root))
            items = {4: 3 * done}
            if done < 3:
                for p in range(2):
                    out[p][5] += m[p]
        for p in range(2):
            if won[p]:
                for i, v in items.items():
                    out[p][i] += v
    return out


def positions(n_games: int, seed: int, greedy: bool):
    """乱択か貪欲法（epsilon 0.2）の対局の、引く前・置く前・終局の全局面。"""
    rng = cc.Rng(seed)
    for _ in range(n_games):
        g = cc.Game()
        while g.phase != cc.OVER:
            yield g
            g.draw_random(rng)
            yield g
            if greedy:
                g.apply(cc.greedy_move(g, rng, 0.2))
            else:
                legal = g.legal_moves()
                g.apply(int(legal[rng.below(len(legal))]))
        yield g


@pytest.mark.parametrize("greedy", [False, True])
def test_breakdown_sums_to_projected_scores(greedy):
    n = 0
    for g in positions(40, 3 + greedy, greedy):
        bd = g.projected_breakdown()
        assert bd.dtype == np.int32 and bd.shape == (2, 6)
        proj = g.projected_scores()
        for p in range(2):
            assert g.scores[p] + int(bd[p, :5].sum()) == proj[p]
        if g.phase == cc.OVER:
            assert not bd.any()
        n += 1
    assert n > 40 * 100


@pytest.mark.parametrize("greedy", [False, True])
def test_breakdown_matches_naive(greedy):
    farmers = 0
    for g in positions(6, 30 + greedy, greedy):
        bd = g.projected_breakdown()
        assert bd.tolist() == naive_breakdown(g)
        farmers += int(bd[:, 5].sum())
    assert farmers > 0


def test_city_tiles_pennants_and_tied_road():
    g = cc.Game()
    play(g, CITY_NARROW_SHIELD, 0, 1, 0, N)  # p0: 開始の都市を北へ延ばす（盾1）
    assert g.projected_breakdown().tolist() == [[2, 1, 0, 0, 0, 0], [0] * 6]
    play(g, STRAIGHT_ROAD, 1, 0, 0, E)  # p1: 開始の道を東へ延ばす
    play(g, BENT_ROAD, 1, -1, 3, E)  # p0: 道 E,S（別の道）
    assert g.projected_breakdown().tolist() == [[2, 1, 1, 0, 0, 0], [0, 0, 2, 0, 0, 0]]
    play(g, BENT_ROAD, 2, 0, 0)  # p1: 道 S,W
    play(g, BENT_ROAD, 2, -1, 1)  # p0: 道 N,W で2つの道をつなぐ（1対1の同数、5枚、未完成）
    assert g.projected_breakdown().tolist() == [[2, 1, 5, 0, 0, 0], [0, 0, 5, 0, 0, 0]]
    assert g.projected_scores() == (8, 5)


def test_monastery():
    g = cc.Game()
    play(g, CHAPEL, 0, -1, 0, MON)  # p0: 周囲は開始タイルだけ
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 2, 0, 0], [0] * 6]
    play(g, STRAIGHT_ROAD, 1, 0, 0)  # p1: 修道院の斜め
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 3, 0, 0], [0] * 6]


def test_fields_and_farmers_below_three_cities():
    g = cc.Game()
    play(g, CITY_LEFT_RIGHT, 0, 1, 0, field(2))  # p0: 南の都市が閉じる。北の都市は開いたまま
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 0, 3, 1], [0] * 6]
    play(g, CITY_TOP, 0, 2, 2, field(0))  # p1: 北の都市を閉じ、その北側の別の草原に置く
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 0, 6, 1], [0, 0, 0, 0, 3, 1]]
    play(g, CITY_TOP, -1, 1, 3)  # p0: p0 の草原に西向きの都市（開いたまま）
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 0, 6, 1], [0, 0, 0, 0, 3, 1]]
    play(g, CITY_TOP, -2, 1, 1)  # p1: それを閉じる。p0 の草原は完成都市3つ
    assert g.projected_breakdown().tolist() == [[0, 0, 0, 0, 9, 0], [0, 0, 0, 0, 3, 1]]
    assert g.projected_scores() == (9, 3)


def features(g: cc.Game, p: int) -> list[int]:
    return [g.scores[p], *g.projected_breakdown()[p].tolist(), g.supply[p]]


def reference_values(g: cc.Game, w) -> list[float]:
    """各合法手（gen_moves の順）を置いた直後の値を、資料の式と同じ足し順で。"""
    me = g.player
    out = []
    for m in g.legal_moves().tolist():
        c = g.copy()
        c.apply(m)
        fm, fo = features(c, me), features(c, 1 - me)
        v = 0.0
        for k in range(8):
            v += w[0][k] * fm[k]
            v += w[1][k] * fo[k]
        out.append(v)
    return out


def decision_positions(n_games: int, seed: int):
    for g in positions(n_games, seed, greedy=True):
        if g.phase == cc.AWAIT_MOVE:
            yield g.copy()


def test_best_move_by_integer_weights_and_ties():
    rng = np.random.default_rng(0)
    checked = ties = 0
    for g in decision_positions(4, 5):
        w = rng.integers(-3, 4, size=(2, 8)).astype(np.float64)
        vals = reference_values(g, w.tolist())
        best = max(vals)
        first = vals.index(best)
        m, v = cc.best_move_by(g, w)
        assert v == best
        assert m == int(g.legal_moves()[first])
        ties += vals.count(best) > 1
        checked += 1
    assert checked > 100 and ties > 10


def test_best_move_by_real_weights():
    rng = np.random.default_rng(1)
    for g in decision_positions(3, 6):
        w = rng.normal(size=(2, 8))
        vals = reference_values(g, w.tolist())
        m, v = cc.best_move_by(g, w)  # 同じ順に足すのでビット一致（積和をまとめない）
        assert v == max(vals)
        assert m == int(g.legal_moves()[vals.index(v)])


def test_best_move_by_finishing_move_uses_final_position():
    w = np.array(W_PROJ, dtype=np.float64)
    seen = 0
    for g in decision_positions(10, 7):
        if sum(g.remaining) != 0:
            continue
        m, v = cc.best_move_by(g, w)
        c = g.copy()
        c.apply(m)
        assert c.phase == cc.OVER
        me = g.player
        assert v == c.scores[me] - c.scores[1 - me]
        seen += 1
    assert seen == 10


def test_best_move_by_batch_matches_single():
    games = list(decision_positions(3, 8))
    w = np.random.default_rng(2).normal(size=(2, 8))
    moves, values = cc.best_move_by_batch(games, w, threads=4)
    assert moves.dtype == np.uint32 and values.dtype == np.float64
    for g, m, v in zip(games, moves.tolist(), values.tolist()):
        assert (m, v) == cc.best_move_by(g, w)


def test_best_move_by_rejects_bad_input():
    g = cc.Game()
    with pytest.raises(ValueError):
        cc.best_move_by(g, np.zeros((2, 8)))  # 引く前
    g.draw(19)
    for bad in (np.zeros((8,)), np.zeros((2, 7)), np.zeros((3, 8))):
        with pytest.raises(ValueError):
            cc.best_move_by(g, bad)
    with pytest.raises(ValueError):
        cc.best_move_by_batch([g, cc.Game()], np.zeros((2, 8)))


def test_projected_weights_pick_greedy_value():
    """W_PROJ は greedy_move（費用0）と同じ値の手を選ぶ。最大が1手だけなら同じ手。"""
    w = np.array(W_PROJ, dtype=np.float64)
    rng = cc.Rng(11)
    same = unique = 0
    for g in decision_positions(10, 12):
        m, v = cc.best_move_by(g, w)
        gm = cc.greedy_move(g, rng, 0.0, 0.0)
        c = g.copy()
        c.apply(gm)
        p = c.projected_scores()
        assert p[g.player] - p[1 - g.player] == v
        vals = reference_values(g, W_PROJ)
        if vals.count(max(vals)) == 1:
            unique += 1
            assert gm == m
        same += gm == m
    assert unique > 50


def python_playout(g: cc.Game, seed: int) -> int:
    rng = cc.Rng(seed)
    c = g.copy()
    me = c.player
    while c.phase != cc.OVER:
        if c.phase == cc.AWAIT_DRAW:
            c.draw_random(rng)
        legal = c.legal_moves()
        c.apply_trusted(int(legal[rng.below(len(legal))]))
    return c.scores[me] - c.scores[1 - me]


def test_random_playouts():
    rng = cc.Rng(4)
    g = cc.Game()
    for _ in range(20):
        g.draw_random(rng)
        legal = g.legal_moves()
        g.apply(int(legal[rng.below(len(legal))]))
    h = g.copy()
    h.draw_random(rng)
    for start in (g, h):
        a = cc.random_playouts(start, 64, seed=100, threads=1)
        assert a.dtype == np.int32 and a.shape == (64,)
        np.testing.assert_array_equal(a, cc.random_playouts(start, 64, seed=100, threads=5))
        assert a.tolist() == [python_playout(start, 100 + i) for i in range(64)]
        assert len(set(a.tolist())) > 5
    assert g.phase == cc.AWAIT_DRAW and h.phase == cc.AWAIT_MOVE  # 局面は変えない
