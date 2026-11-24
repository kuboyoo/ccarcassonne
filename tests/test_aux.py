"""補助の教師（docs/OBSERVATION.md「補助の教師」）。手書きの場面と、テスト側の独立実装との照合。"""

import numpy as np
from naive import aux_targets, observe
from records import Recorder, bundle, placements, replay, trace_games

import ccarcassonne as cc
from ccarcassonne import pack_move as mv

CHAPEL, CITY_DIAG, CITY_NARROW, CITY_TOP, STRAIGHT_ROAD, THREE_SPLIT = 1, 9, 12, 14, 22, 23
N, E, S, W, MON = 1, 2, 3, 4, 13
SIDE, HALF, MONASTERY = 0, 4, 12  # 13個の欄の先頭
T = 224


def field(half: int) -> int:
    return 5 + half


def finish_far(rec: Recorder, seed: int = 1) -> dict:
    """残りを、ミープルを置かずに原点から最も遠いマスへ置いて終局まで進める。"""
    rng = cc.Rng(seed)
    while rec.g.phase != cc.OVER:
        rec.draw_random(rng)
        moves = [m for m in rec.g.legal_moves().tolist() if m & 15 == 0]

        def far(m):
            x, y, _, _ = cc.unpack_move(m)
            return (abs(x) + abs(y), -m)

        rec.apply(max(moves, key=far))
    return rec.game()


def scene(opening) -> dict:
    rec = Recorder()
    for t, x, y, rot, slot in opening:
        rec.draw(t)
        rec.apply(mv(x, y, rot, slot))
    return finish_far(rec)


def encode_at(game, ply, phase):
    return cc.encode_positions(bundle([game]), [0], [ply], [phase], [0], T)


def tile_token(enc, i):
    return int(enc["n_frontier"][0]) + i


def test_city_completed_midgame():
    game = scene([(CITY_TOP, 0, 1, 2, S)])  # p0 が開始の都市を閉じて 4点
    assert game["final_scores"] == [4, 0]
    a = encode_at(game, 0, cc.AWAIT_MOVE)  # 自分 = p0
    start = tile_token(a, 0)
    assert a["aux_owner"][0, start, SIDE + 0] == 1
    assert a["aux_complete"][0, start, 0] == 1
    assert a["aux_points"][0, start, SIDE + 0] == 4
    assert a["final_scores"][0].tolist() == [4, 0]
    # 誰も得点しない地物（開始タイルの南の草原・東西の道）、草原の辺・都市の辺の半辺には教師がない
    assert a["aux_owner"][0, start, SIDE + 1] == 0 and a["aux_points"][0, start, SIDE + 1] == 0
    assert a["aux_owner"][0, start, HALF + 4] == 0 and a["aux_points"][0, start, HALF + 4] == 0
    assert a["aux_owner"][0, start, SIDE + 2] == -1 and a["aux_complete"][0, start, 2] == -1
    assert a["aux_owner"][0, start, HALF + 0] == -1 and a["aux_owner"][0, start, MONASTERY] == -1
    assert a["aux_complete"][0, start, 4] == -1
    # frontier には帰属の教師がなく、タイルには埋まりの教師がない
    nf = int(a["n_frontier"][0])
    assert (a["aux_owner"][0, :nf] == -1).all() and (a["aux_filled"][0, nf:] == -1).all()
    assert (a["aux_owner"][0, int(a["n_tokens"][0]):] == -1).all()

    b = encode_at(game, 0, cc.AWAIT_DRAW)  # 置いた直後。自分 = p1
    placed = tile_token(b, 1)
    assert b["aux_owner"][0, tile_token(b, 0), SIDE + 0] == 2
    assert b["aux_owner"][0, placed, SIDE + 2] == 2 and b["aux_points"][0, placed, SIDE + 2] == 4
    assert b["final_scores"][0].tolist() == [0, 4]


def test_tie_scores_both():
    game = scene([
        (CITY_NARROW, 0, 1, 0, N),  # p0
        (CHAPEL, 1, 1, 0, 0),  # p1
        (STRAIGHT_ROAD, -1, 0, 0, 0),  # p0
        (CITY_TOP, 1, 2, 3, W),  # p1
        (CITY_DIAG, 0, 2, 1, 0),  # p0: 2つの都市をつないで閉じる。両者 8点
    ])
    assert game["final_scores"] == [8, 8]
    a = encode_at(game, 4, cc.AWAIT_MOVE)
    for i, side in ((0, 0), (1, 0), (4, 3)):  # 開始タイル北・(0,1) 北・(1,2) 西
        tok = tile_token(a, i)
        assert a["aux_owner"][0, tok, SIDE + side] == 3
        assert a["aux_points"][0, tok, SIDE + side] == 8
        assert a["aux_complete"][0, tok, side] == 1


def test_unfinished_field_and_monastery_scored_at_end():
    game = scene([
        (CHAPEL, 0, -1, 0, MON),  # p0: 修道院
        (THREE_SPLIT, 1, 0, 0, W),  # p1: 開始タイルの道（西の端は開いている）
        (CITY_TOP, 0, 1, 2, 0),  # p0: 開始の都市を閉じる（ミープルなし、得点なし）
        (STRAIGHT_ROAD, -1, 0, 0, field(0)),  # p1: 閉じた都市に接する草原
    ])
    a = encode_at(game, 3, cc.AWAIT_DRAW)  # 自分 = p0
    start, chapel, field_tile = tile_token(a, 0), tile_token(a, 1), tile_token(a, 4)
    assert a["aux_owner"][0, chapel, MONASTERY] == 1
    assert a["aux_owner"][0, start, SIDE + 1] == 2  # 道
    assert a["aux_complete"][0, start, 1] == 0  # 終局まで未完成の道
    assert a["aux_owner"][0, field_tile, HALF + 0] == 2  # 草原
    assert a["aux_owner"][0, start, HALF + 7] == 2  # 開始タイルの北の草原（同じ地物）
    assert a["aux_owner"][0, start, SIDE + 0] == 0 and a["aux_complete"][0, start, 0] == 1  # 誰もいない完成都市
    mon = int(a["aux_points"][0, chapel, MONASTERY])
    road = int(a["aux_points"][0, start, SIDE + 1])
    fld = int(a["aux_points"][0, field_tile, HALF + 0])
    assert fld >= 3 and fld % 3 == 0 and road >= 3 and 1 <= mon <= 9
    assert game["final_scores"] == [mon, road + fld]  # ほかに得点はない
    assert a["final_scores"][0].tolist() == [mon, road + fld]


def test_frontier_filled():
    game = scene([(CITY_TOP, 0, 1, 2, S)])
    final = {(x, y) for x, y, _, _ in replay(game)[-1][1].tiles().tolist()}
    seen = set()
    for ply in (0, 30, 60):
        enc = encode_at(game, ply, cc.AWAIT_DRAW)
        g = replay(game)[ply][1]
        frontier = observe(g)["kinds"][: int(enc["n_frontier"][0])]
        got = enc["aux_filled"][0, : len(frontier)].tolist()
        assert got == [int((x, y) in final) for _, x, y in frontier]
        seen.update(got)
    assert seen == {0, 1}


def test_matches_naive_on_traces():
    games = trace_games()[9:27]
    b = bundle(games)
    gi, ply, phase, want = [], [], [], []
    for i, game in enumerate(games):
        steps = replay(game)
        final = steps[-1][1]
        for k in range(1, len(steps) - 1, 7):
            for ph, pos in ((cc.AWAIT_MOVE, steps[k][0]), (cc.AWAIT_DRAW, steps[k][1])):
                obs = observe(pos)
                want.append((obs["n_tokens"], aux_targets(pos, obs, final, placements(game))))
                gi.append(i)
                ply.append(k)
                phase.append(ph)
    enc = cc.encode_positions(b, gi, ply, phase, [0] * len(gi), T)
    for row, (n, w) in enumerate(want):
        for key in ("aux_owner", "aux_complete", "aux_points", "aux_filled"):
            assert enc[key][row, :n].tolist() == w[key], (key, row)
            assert (enc[key][row, n:] == -1).all()
        assert enc["final_scores"][row].tolist() == w["final_scores"]
    assert enc["aux_owner"].dtype == np.int8 and enc["final_scores"].dtype == np.int16
