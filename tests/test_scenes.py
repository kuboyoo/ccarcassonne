"""手書きの場面（DESIGN §6-2、RULES.md の各項）。

開始タイル city_top_straight_road は (0,0): 北が都市、東西が道、南が草原。
"""

import pytest

import ccarcassonne as cc
from ccarcassonne import pack_move as mv
from ccarcassonne import ucp

BENT_ROAD, CHAPEL, CHAPEL_ROAD = 0, 1, 2
CITY_DIAG = 9  # city_diagonal_top_right: 都市 N,E
CITY_LEFT_RIGHT = 11  # 都市 N と S が別の断片
CITY_NARROW, CITY_NARROW_SHIELD = 12, 13  # 都市 N-S
CITY_TOP = 14  # 都市 N
CROSSROADS = 20
FULL_CITY = 21
STRAIGHT_ROAD = 22  # 道 E-W
THREE_SPLIT = 23  # 道 E,S,W が別の断片

N, E, S, W = 1, 2, 3, 4  # 都市・道の slot（1+辺）
MON = 13


def field(half: int) -> int:
    return 5 + half


def play(g: cc.Game, ttype: int, x: int, y: int, rot: int, slot: int = 0) -> None:
    g.draw(ttype)
    m = mv(x, y, rot, slot)
    assert g.is_legal(m), (ttype, x, y, rot, slot)
    g.apply(m)


def test_pack_unpack():
    m = mv(-3, 5, 2, 13)
    assert m == ((((5 + 128) << 8) | (-3 + 128)) << 6) | (2 << 4) | 13
    assert cc.unpack_move(m) == (-3, 5, 2, 13)


def test_initial_state():
    g = cc.Game()
    assert g.phase == cc.AWAIT_DRAW and g.player == 0
    assert list(g.scores) == [0, 0] and list(g.supply) == [7, 7]
    assert sum(g.remaining) == 71
    assert g.tiles().tolist() == [[0, 0, cc.START_TYPE, 0]]


def test_city_completed():
    g = cc.Game()
    play(g, CITY_TOP, 0, 1, 2, S)  # 都市を南へ向けて閉じ、ミープルを置く
    assert list(g.scores) == [4, 0]  # 2枚×2
    assert list(g.supply) == [7, 7]  # 完成でミープルが戻る
    assert g.phase == cc.AWAIT_DRAW and g.player == 1


def test_city_with_pennant():
    g = cc.Game()
    play(g, CITY_NARROW_SHIELD, 0, 1, 0, N)
    assert list(g.supply) == [6, 7]
    play(g, CITY_TOP, 0, 2, 2)
    assert list(g.scores) == [8, 0]  # (3枚＋盾1)×2
    assert list(g.supply) == [7, 7]


def test_road_completed():
    g = cc.Game()
    play(g, THREE_SPLIT, 1, 0, 0, W)  # 西の道が開始タイルの道とつながる（東の端は止まる）
    play(g, THREE_SPLIT, -1, 0, 2)  # 東の道で西の端を止める
    assert list(g.scores) == [3, 0]
    assert list(g.supply) == [7, 7]


def test_road_blocked_meeple_is_illegal():
    g = cc.Game()
    play(g, THREE_SPLIT, 1, 0, 0, W)
    g.draw(THREE_SPLIT)
    assert not g.is_legal(mv(-1, 0, 2, E))
    with pytest.raises(ValueError):
        g.apply(mv(-1, 0, 2, E))


def test_monastery_completed():
    g = cc.Game()
    play(g, CHAPEL, 0, -1, 0, MON)  # p0
    rest = [
        (STRAIGHT_ROAD, 1, 0, 0),
        (STRAIGHT_ROAD, -1, 0, 0),
        (CHAPEL, 1, -1, 0),
        (CHAPEL, -1, -1, 0),
        (CHAPEL, 0, -2, 0),
        (CHAPEL_ROAD, 1, -2, 2),
    ]
    for t, x, y, rot in rest:
        play(g, t, x, y, rot)
        assert list(g.scores) == [0, 0]
    assert g.projected_scores() == (8, 0)  # 1 ＋ 周囲7
    play(g, CHAPEL_ROAD, -1, -2, 2)
    assert list(g.scores) == [9, 0]
    assert list(g.supply) == [7, 7]


def test_tie_scores_both():
    g = cc.Game()
    play(g, CITY_NARROW, 0, 1, 0, N)  # p0: 開始の都市を北へ延ばす
    play(g, CHAPEL, 1, 1, 0)  # p1
    play(g, STRAIGHT_ROAD, -1, 0, 0)  # p0
    play(g, CITY_TOP, 1, 2, 3, W)  # p1: 西向きの都市（別の地物）
    play(g, CITY_DIAG, 0, 2, 1)  # p0: 都市 E,S で2つをつないで閉じる
    assert list(g.scores) == [8, 8]  # 4枚×2 を両者
    assert list(g.supply) == [7, 7]


def test_two_pieces_of_one_tile_count_once():
    g = cc.Game()
    play(g, CROSSROADS, 1, 0, 0, N)  # p0: 北の道
    play(g, BENT_ROAD, 1, 1, 3)  # 道 E,S
    play(g, BENT_ROAD, 2, 1, 0)  # 道 S,W
    play(g, BENT_ROAD, 2, 0, 1)  # 道 W,N: 十字路の北と東の断片が同じ環になる
    assert list(g.scores) == [4, 0]  # 十字路は1枚と数える（4枚）
    assert list(g.supply) == [7, 7]


def test_field_end_scoring():
    g = cc.Game()
    play(g, CITY_LEFT_RIGHT, 0, 1, 0, field(2))  # 南の都市は開始の都市と閉じる。北の都市は開いたまま
    assert list(g.scores) == [0, 0]  # 完成したがミープルなし
    assert g.projected_scores() == (3, 0)  # 完成した都市1つ×3（未完成の都市は数えない）
    play(g, CITY_TOP, 0, 2, 2)  # p1: 北の都市を閉じる
    assert g.projected_scores() == (6, 0)
    assert list(g.scores) == [0, 0]  # 草原は終局まで得点しない


def test_field_counts_each_completed_city_once():
    g = cc.Game()
    play(g, CITY_TOP, 0, 1, 2)  # 開始の都市を閉じる
    play(g, STRAIGHT_ROAD, 1, 0, 0, field(0))  # p1: 開始タイルの道の北の草原（閉じた都市に接する）
    assert g.projected_scores() == (0, 3)
    play(g, CHAPEL, 1, 1, 0)  # 草原が (0,1) の草原ともつながり、同じ都市に2つの断片で接する
    assert g.projected_scores() == (0, 3)


def test_field_joined_through_another_piece_is_occupied():
    """docs/RULES.md「占有の判定」の例: 置いた後に同じタイルの別の草原の断片を経由して占有された草原とつながる断片には置けない。"""
    g = ucp.from_cpn("D0,0@0;J0,1@2;E0,-1@1+CE1;A-1,0@1+M0;S1,-1@1+FNNW1 / 0,0 / 0 / J / -")
    nnw, ssw = mv(1, 0, 1, field(0)), mv(1, 0, 1, field(5))
    assert ucp.format_move(nnw, g.cur_type) == "1,0@1+FNNW"
    assert not g.is_legal(ssw)  # 直接、後手の農夫の草原に接する
    assert not g.is_legal(nnw)  # 直接接する草原は空きだが、FSSW を経由して後手の農夫の草原とつながる
    legal = set(g.legal_moves().tolist())
    assert nnw not in legal and ssw not in legal
    assert {mv(1, 0, 1, s) for s in (0, E, S)} <= legal  # 置かない手、都市、道は置ける
    with pytest.raises(ValueError):
        g.apply(nnw)
    # 検証なしの適用（先方の履歴の再生）は先方と同じ意味で置ける。置いた後は同じ草原に両者の農夫がいる
    g.apply_trusted(nnw)
    bd = g.projected_breakdown()
    assert bd[:, 4].tolist() == [3, 3]  # 同数で両者が満点
    assert bd[:, 5].tolist() == [1, 1]  # 農夫が1人ずつ


def test_no_meeple_without_supply():
    g = cc.Game()
    p0 = [
        (CHAPEL, 0, -1, 0, MON),
        (CHAPEL, 1, -1, 0, MON),
        (CHAPEL, 2, -1, 0, MON),
        (CHAPEL, 3, -1, 0, MON),
        (CHAPEL_ROAD, 4, -1, 2, MON),
        (CHAPEL_ROAD, 5, -1, 2, MON),
        (CITY_TOP, 6, -1, 2, S),
    ]
    for i, (t, x, y, rot, slot) in enumerate(p0):
        play(g, t, x, y, rot, slot)
        play(g, STRAIGHT_ROAD, i + 1, 0, 0)  # p1
    assert list(g.supply) == [0, 7]
    g.draw(CITY_TOP)
    moves = g.legal_moves()
    assert len(moves) > 0
    assert all(cc.unpack_move(int(m))[3] == 0 for m in moves)
    assert not g.is_legal(mv(0, 1, 2, S))
    assert g.is_legal(mv(0, 1, 2, 0))


def test_unplaceable_tile_is_discarded():
    g = cc.Game()
    assert g.placeable_mask() >> FULL_CITY & 1
    play(g, CITY_TOP, 0, 1, 2)  # 開始の都市を閉じると、全面都市はどこにも置けない
    assert not g.placeable_mask() >> FULL_CITY & 1
    types, weights = g.chance_outcomes()
    assert FULL_CITY not in list(types)
    assert sum(weights) == sum(g.remaining) - 1
    with pytest.raises(ValueError):
        g.draw(FULL_CITY)
    with pytest.raises(ValueError):
        g.discard(CITY_TOP)  # 置ける種類は捨てられない
    g.discard(FULL_CITY)
    assert g.remaining[FULL_CITY] == 0
    assert g.phase == cc.AWAIT_DRAW
    with pytest.raises(ValueError):
        g.discard(FULL_CITY)  # 残っていない


def test_game_over():
    g = cc.Game()
    rng = cc.Rng(1)
    n = 0
    while g.phase != cc.OVER:
        g.draw_random(rng)
        moves = g.legal_moves()
        g.apply(int(moves[n % len(moves)]))
        n += 1
    assert sum(g.remaining) == 0
    assert len(g.legal_moves()) == 0
    assert list(g.supply) == [7, 7]  # 終局処理で全部戻る
    assert g.projected_scores() == tuple(g.scores)
    assert len(g.tiles()) == 1 + n
    with pytest.raises(ValueError):
        g.apply(int(moves[0]))
    with pytest.raises(ValueError):
        g.draw(0)


# 全面都市だけが最後に残り、どこにも置けなくなる置き方（type, x, y, rot）。貪欲探索で見つけたもの
LAST_UNPLACEABLE = [
    (15, 0, 1, 2), (17, 1, 0, 0), (17, -1, 1, 2), (19, 1, 1, 2), (14, 2, 0, 0), (19, 1, -1, 1), (19, 2, 1, 2),
    (13, 1, 2, 1), (14, 2, 2, 3), (18, 3, 1, 2), (15, -1, 2, 1), (18, -1, 0, 0), (13, -2, 1, 0), (15, -2, 2, 2),
    (14, 1, 3, 1), (6, 0, 2, 3), (16, 0, 3, 2), (18, 2, 3, 3), (12, 1, 4, 1), (14, -2, 0, 0), (11, -3, 1, 0),
    (17, 0, 4, 1), (6, -1, 3, 3), (14, 3, 0, 0), (11, 2, -1, 1), (0, 0, 5, 3), (2, 3, 2, 2), (11, 4, 1, 0),
    (23, 5, 1, 3), (16, 4, 0, 0), (10, 4, 2, 1), (2, 0, -1, 2), (20, 1, -2, 0), (22, 2, -2, 0), (4, 3, -1, 1),
    (0, 1, -3, 1), (23, -2, -1, 0), (22, 1, 5, 0), (7, 2, 4, 3), (23, -1, -1, 1), (7, 0, -2, 2), (0, 1, 6, 1),
    (23, 2, 6, 3), (0, 1, 7, 3), (0, 3, 6, 1), (7, 2, 5, 1), (10, 3, 5, 2), (0, 4, 6, 2), (22, -3, -1, 0),
    (22, -1, 5, 1), (0, 4, 5, 3), (5, 3, 4, 0), (8, 4, 4, 2), (9, 4, 3, 3), (8, 5, 2, 3), (22, -4, 1, 1),
    (9, -3, 0, 3), (0, 5, 6, 0), (22, 4, 7, 1), (22, 4, 8, 1), (22, -4, -1, 0), (0, -3, -2, 3), (1, 1, -4, 0),
    (1, 0, 7, 0), (1, 2, -3, 0), (1, 1, -5, 0), (3, 0, -4, 2), (9, -1, -4, 0), (3, -1, -3, 0), (3, -2, -3, 2),
]


def test_game_ends_when_nothing_placeable_remains():
    g = cc.Game()
    for t, x, y, rot in LAST_UNPLACEABLE[:-1]:
        play(g, t, x, y, rot)
    t, x, y, rot = LAST_UNPLACEABLE[-1]
    g.draw(t)
    assert [i for i, c in enumerate(g.remaining) if c] == [FULL_CITY]
    g.apply(mv(x, y, rot, 0))  # 残りの全面都市は置けないので捨てて終局
    assert g.phase == cc.OVER
    assert sum(g.remaining) == 0
    assert len(g.tiles()) == 71
