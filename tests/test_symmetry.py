"""盤の対称（docs/OBSERVATION.md「対称」「検証」）。"""

import numpy as np
import pytest
from naive import ROT, aux_targets, observe, slot_of
from records import bundle, placements, replay, trace_games

import ccarcassonne as cc

SYMS = range(8)
BEND_LEFT, BEND_RIGHT = 17, 18
OBS_KEYS = ("tokens", "coords", "features", "n_tokens", "n_frontier", "globals")
T = 224
AUX_KEYS = ("aux_owner", "aux_complete", "aux_points", "aux_filled", "final_scores")


def map_xy(x, y, sym):
    for _ in range(sym & 3):
        x, y = y, -x
    return (-x, y) if sym & 4 else (x, y)


def map_side(s, sym):
    s = (s + (sym & 3)) % 4
    return (4 - s) % 4 if sym & 4 else s


def map_half(h, sym):
    s, k = divmod(h, 2)
    s = (s + (sym & 3)) % 4
    return ((4 - s) % 4) * 2 + 1 - k if sym & 4 else s * 2 + k


def map_piece(p, sym):
    kind, sides, halves, pennant, adj = p
    return (
        kind,
        frozenset(map_side(s, sym) for s in sides),
        frozenset(map_half(h, sym) for h in halves),
        pennant,
        frozenset(frozenset(map_side(s, sym) for s in c) for c in adj),
    )


def compose(a, b):
    """a をかけてから b をかけたものと同じ sym（座標の写像で探す）。"""
    pts = [(1, 2), (-3, 5)]
    (c,) = [c for c in SYMS if all(map_xy(*map_xy(x, y, a), b) == map_xy(x, y, c) for x, y in pts)]
    return c


def test_transform_type():
    for t in range(cc.NUM_TYPES):
        for s in SYMS:
            u = cc.transform_type(t, s)
            assert u == ({BEND_LEFT: BEND_RIGHT, BEND_RIGHT: BEND_LEFT}.get(t, t) if s & 4 else t)
    assert cc.transform_type(cc.START_TYPE, 4) == cc.START_TYPE


def test_transform_move_maps_shapes():
    for t in range(cc.NUM_TYPES):
        for r in range(4):
            pieces, canon = ROT[t][r]
            if canon != r:
                continue
            for s in SYMS:
                u = cc.transform_type(t, s)
                for slot in [0] + [slot_of(p) for p in pieces]:
                    x, y, r2, slot2 = cc.unpack_move(cc.transform_move(cc.pack_move(2, -3, r, slot), t, s))
                    assert (x, y) == map_xy(2, -3, s)
                    assert ROT[u][r2][1] == r2  # 正規の回転
                    assert ROT[u][r2][0] == frozenset(map_piece(p, s) for p in pieces)
                    if slot:
                        (p,) = [p for p in pieces if slot_of(p) == slot]
                        assert slot2 == slot_of(map_piece(p, s))
                    else:
                        assert slot2 == 0


def test_transform_move_inverse_and_composition():
    for t in range(cc.NUM_TYPES):
        for r in range(4):
            pieces, canon = ROT[t][r]
            if canon != r:
                continue
            for slot in [0] + [slot_of(p) for p in pieces]:
                m = cc.pack_move(-4, 7, r, slot)
                for a in SYMS:
                    ma, ta = cc.transform_move(m, t, a), cc.transform_type(t, a)
                    for b in SYMS:
                        mb = cc.transform_move(ma, ta, b)
                        assert mb == cc.transform_move(m, t, compose(a, b))
                        if compose(a, b) == 0:
                            assert mb == m and cc.transform_type(ta, b) == t
    assert cc.transform_move(cc.pack_move(1, 0, 0, 0), 22, 0) == cc.pack_move(1, 0, 0, 0)


def test_initial_game_per_sym():
    for s in SYMS:
        g = cc.Game(s)
        x, y, t, r = g.tiles().tolist()[0]
        assert (x, y, t) == (0, 0, cc.START_TYPE)
        assert ROT[t][r][0] == frozenset(map_piece(p, s) for p in ROT[cc.START_TYPE][0][0])
        assert sum(g.remaining) == 71


def _games():
    return trace_games()[:3]


@pytest.mark.parametrize("sym", SYMS)
def test_transformed_games_are_equivalent(sym):
    games = _games()
    b = bundle(games)
    for gi, game in enumerate(games):
        orig, trans = replay(game, 0), replay(game, sym)
        for ply, ((o0, o1), (t0, t1)) in enumerate(zip(orig, trans)):
            assert list(o1.scores) == list(t1.scores) and list(o1.supply) == list(t1.supply)
            for o, t in ((o0, t0), (o1, t1)):
                if o.phase == cc.OVER:
                    continue
                eo, et = cc.encode([o], [sym], T), cc.encode([t], [0], T)
                for k in OBS_KEYS:
                    np.testing.assert_array_equal(eo[k], et[k], err_msg=f"{k} game {gi} ply {ply}")
                # 合法手の添字: 元の手を変換した手の添字が一致（並びはそれぞれの gen_moves の順）
                ids_t = dict(zip(t.legal_moves().tolist(), et["legal_ids"].tolist()))
                mapped = [ids_t[cc.transform_move(m, o.cur_type, sym)] for m in o.legal_moves().tolist()]
                assert eo["legal_ids"].tolist() == mapped
                assert len(ids_t) == len(mapped)
        # 補助の教師: 変換した対局を sym=0 で素朴に求めたものと、元の棋譜を sym で encode_positions したもの
        tg = {**game, "moves": [cc.transform_move(m, t, sym) for m, t in zip(game["moves"], game["draws"])]}
        final_t = trans[-1][1]
        for ply, phase in ((10, cc.AWAIT_MOVE), (40, cc.AWAIT_DRAW)):
            pos = trans[ply][0 if phase == cc.AWAIT_MOVE else 1]
            obs = observe(pos)
            want = aux_targets(pos, obs, final_t, placements(tg))
            got = cc.encode_positions(b, [gi], [ply], [phase], [sym], T)
            n = obs["n_tokens"]
            for k in AUX_KEYS:
                g = got[k][0, :n] if k != "final_scores" else got[k][0]
                assert g.tolist() == want[k], (k, gi, ply)
