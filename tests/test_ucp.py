"""UCP の表記と棋譜（docs/PROTOCOL.md §6）。"""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import DATA

import ccarcassonne as cc

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gen_ucp_reference", ROOT / "tools" / "gen_ucp_reference.py")
gen_ucp_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_ucp_reference)

UCP = DATA / "ucp"
KEYS = ("draws", "discards", "discard_offsets", "moves", "game_offsets", "final_scores")
L = {c: t for t, c in enumerate(cc.TYPE_LETTERS)}
START = "D0,0@0 / 0,0 / 0 / - / -"


def positions(n_games: int, seed: int, greedy: bool):
    """乱択か貪欲法の局を打ち、毎局面（引く前・手持ち・終局）の Game の複製を返す。"""
    rng = cc.Rng(seed)
    for _ in range(n_games):
        g = cc.Game()
        yield g.copy()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            yield g.copy()
            if greedy:
                g.apply(cc.greedy_move(g, rng, 0.1, 2.5))
            else:
                ms = g.legal_moves()
                g.apply(int(ms[rng.below(len(ms))]))
            yield g.copy()


def all_positions():
    yield from positions(15, 1, greedy=False)
    yield from positions(15, 2, greedy=True)


# ---- 種類の記号 ------------------------------------------------------------------


def test_type_letters_match_protocol_table():
    tiles = json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]
    assert cc.TYPE_LETTERS == "".join(t["letter"] for t in tiles)
    assert sorted(cc.TYPE_LETTERS) == [chr(ord("A") + i) for i in range(24)]
    text = (ROOT / "docs" / "PROTOCOL.md").read_text()
    rows = re.findall(r"^\| ([A-X]) \| (\d+) \| (\w+)[^|]*\| ([A-X]) \| (\d+) \| (\w+)[^|]*\|$", text, re.M)
    table = {c: (int(n), i) for r in rows for c, n, i in (r[:3], r[3:])}
    assert len(table) == 24
    for t in tiles:
        assert table[t["letter"]] == (t["count"], t["id"])
    assert cc.TYPE_LETTERS[cc.START_TYPE] == "D"
    assert list(cc.tile_table()["count"]) == [t["count"] for t in tiles]


# ---- 手 ------------------------------------------------------------------------


def test_move_round_trip_over_all_legal_moves():
    pat = re.compile(r"^-?\d+,-?\d+@[0-3](\+(C[NESW]|R[NESW]|F(NNW|NNE|ENE|ESE|SSE|SSW|WSW|WNW)|M))?$")
    checked = 0
    for g in all_positions():
        if g.phase != cc.AWAIT_MOVE:
            continue
        t = g.cur_type
        ms = g.legal_moves().tolist()
        texts = [cc.format_move(m, t) for m in ms]
        assert len(set(texts)) == len(texts)
        for m, s in zip(ms, texts):
            assert pat.match(s), s
            assert cc.parse_move(s, t) == m
        checked += len(ms)
    assert checked > 50_000


def test_move_examples():
    m = cc.pack_move(1, 0, 0, 3)  # V の基準の向きの道は S と W。正準形は最小の辺 S
    assert cc.format_move(m, L["V"]) == "1,0@0+RS"
    assert cc.parse_move("1,0@0+RS", L["V"]) == m
    assert cc.parse_move("1,0@0+RW", L["V"]) == m
    assert cc.format_move(cc.pack_move(1, 0, 2, 0), L["V"]) == "1,0@2"
    assert cc.format_move(cc.pack_move(2, 3, 0, 13), L["B"]) == "2,3@0+M"
    assert cc.format_move(cc.pack_move(-3, -1, 0, 5), L["B"]) == "-3,-1@0+FNNW"
    assert cc.parse_move("-3,-1@0+FWSW", L["B"]) == cc.pack_move(-3, -1, 0, 5)
    assert cc.parse_move("-3,-1@3+FWSW", L["B"]) == cc.pack_move(-3, -1, 0, 5)


def test_alternative_forms_are_canonicalized():
    tb = cc.tile_table()
    names_side, names_half = "NESW", ["NNW", "NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW"]
    kinds = {1: "C", 2: "R", 3: "F", 4: "M"}
    n = 0
    for t in range(24):
        nr = int(tb["num_rot"][t])
        for rot in range(nr):
            for p in range(int(tb["num_pieces"][t][rot])):
                m = cc.pack_move(5, -2, rot, int(tb["slot"][t][rot][p]))
                k = int(tb["kind"][t][rot][p])
                if k == 4:
                    alts = ["M"]
                elif k == 3:
                    alts = ["F" + names_half[h] for h in range(8) if tb["half_mask"][t][rot][p] >> h & 1]
                else:
                    alts = [kinds[k] + names_side[s] for s in range(4) if tb["side_mask"][t][rot][p] >> s & 1]
                canon = cc.format_move(m, t)
                assert canon == f"5,-2@{rot}+{alts[0]}"
                for r2 in range(rot, 4, nr):
                    for a in alts:
                        assert cc.parse_move(f"5,-2@{r2}+{a}", t) == m
                        n += 1
            for r2 in range(rot, 4, nr):
                assert cc.parse_move(f"5,-2@{r2}", t) == cc.pack_move(5, -2, rot, 0)
    assert n > 300


@pytest.mark.parametrize("text", [
    "", "1,0", "1,0@", "1,0@4", "1,0@-1", "a,0@0", "1,0@0+", "1,0@0+X", "1,0@0+CN1", "1,0@0+RQ", "1;0@0",
    " 1,0@0", "1,0@0 ", "1,0@0+FNN", "1,0@0+MN", "72,0@0", "0,-72@0", "+1,0@0", "1,0@02",
])
def test_bad_move_format(text):
    with pytest.raises(ValueError):
        cc.parse_move(text, L["V"])


def test_feature_kind_must_match():
    with pytest.raises(ValueError):
        cc.parse_move("1,0@0+CS", L["V"])  # V の南は道
    with pytest.raises(ValueError):
        cc.parse_move("1,0@0+RN", L["V"])  # 北は草原
    with pytest.raises(ValueError):
        cc.parse_move("1,0@0+M", L["V"])
    with pytest.raises(ValueError):
        cc.parse_move("1,0@0+FNNW", L["C"])  # 全面の都市に草原はない
    with pytest.raises(ValueError):
        cc.format_move(cc.pack_move(0, 1, 0, 13), L["V"])  # 断片のない slot


# ---- 引きと手番 -------------------------------------------------------------------


def test_turn_round_trip_and_canonical_discards():
    m = cc.pack_move(1, 0, 0, 3)
    assert cc.format_turn([L["C"]], L["V"], m) == "xC V:1,0@0+RS"
    assert cc.format_turn([], L["U"]) == "U"
    assert cc.format_turn([L["X"], L["C"], L["C"]], L["U"]) == "xC xC xX U"
    assert cc.parse_turn("xC V:1,0@0+RW") == ([L["C"]], L["V"], m)
    assert cc.parse_turn("xX xC U") == (sorted([L["X"], L["C"]]), L["U"], None)
    for bad in ["", "xC", "V:1,0@0+RS xC", "xV:1,0@0", "Y", "x", "xc V", "V:", "V 1,0@0", "V:1,0@0+RS U"]:
        with pytest.raises(ValueError):
            cc.parse_turn(bad)


def test_play_turns():
    g = cc.Game()
    cc.play_turns(g, "V:1,0@0+RW E:0,1@2 U")
    assert g.phase == cc.AWAIT_MOVE and g.cur_type == L["U"] and g.player == 0
    assert cc.to_cpn(g) == "D0,0@0;V1,0@0+RS0;E0,1@2 / 0,0 / 0 / U / -"
    # docs/PROTOCOL.md §4 の流れの例
    g = cc.Game()
    cc.play_turns(g, "V:1,0@0+RS E:0,1@2 xC U")
    assert cc.to_cpn(g) == "D0,0@0;V1,0@0+RS0;E0,1@2 / 0,0 / 0 / U / C"
    assert g.is_legal(cc.parse_move("2,0@1+RN", g.cur_type))
    for bad in ["V:1,0@0+RS U E:0,1@2", "V:5,5@0", "xV V:1,0@0", "V:1,0@2", "V:1,0@0+RS E:0,1@2 U:-1,0@0+RE"]:
        with pytest.raises(ValueError):
            cc.play_turns(cc.Game(), bad)


# ---- CPN ------------------------------------------------------------------------


def _same_position(a: cc.Game, b: cc.Game):
    assert (a.phase, a.player, a.scores, a.supply, a.remaining) == (b.phase, b.player, b.scores, b.supply, b.remaining)
    if a.phase == cc.AWAIT_MOVE:
        assert a.cur_type == b.cur_type
    assert a.projected_scores() == b.projected_scores()
    assert a.placeable_mask() == b.placeable_mask()
    assert np.array_equal(a.legal_moves(), b.legal_moves())
    assert np.array_equal(a.tiles(), b.tiles())
    assert sorted(map(tuple, a.meeples().tolist())) == sorted(map(tuple, b.meeples().tolist()))


def _continue(g: cc.Game, seed: int) -> list:
    rng = cc.Rng(seed)
    out = []
    while g.phase != cc.OVER:
        if g.phase == cc.AWAIT_DRAW:
            g.draw_random(rng)
        ms = g.legal_moves()
        g.apply(int(ms[rng.below(len(ms))]))
        out.append((g.scores, g.projected_scores(), g.supply, len(ms)))
    return out + [cc.to_cpn(g)]


def test_initial_cpn():
    assert cc.to_cpn(cc.Game()) == START
    _same_position(cc.from_cpn(START), cc.Game())
    _same_position(cc.from_cpn("D0,0@0/0,0/0/-/-"), cc.Game())
    # 受理する範囲の別表記と、順不同の捨て札
    alt = cc.from_cpn("D0,0@0;V1,0@0+RW0;E0,1@2 / 12,8 / 0 / - / XC")
    assert cc.to_cpn(alt) == "D0,0@0;V1,0@0+RS0;E0,1@2 / 12,8 / 0 / - / CX"


def test_cpn_round_trip_and_continuation():
    n = 0
    for i, g in enumerate(all_positions()):
        text = cc.to_cpn(g)
        r = cc.from_cpn(text)
        assert cc.to_cpn(r) == text
        _same_position(g, r)
        if i % 23 == 0:
            assert _continue(g.copy(), i) == _continue(r, i)
        n += 1
    assert n > 4000


def test_cpn_over_has_no_meeples_and_all_discards():
    g = list(positions(1, 5, greedy=True))[-1]
    assert g.phase == cc.OVER
    text = cc.to_cpn(g)
    tiles, scores, player, hand, discards = (f.strip() for f in text.split("/"))
    assert hand == "#" and "+" not in tiles
    assert scores == f"{g.scores[0]},{g.scores[1]}"
    assert len(tiles.split(";")) + (0 if discards == "-" else len(discards)) == 72


@pytest.mark.parametrize("text", [
    "",
    "D0,0@0 / 0,0 / 0 / -",
    "D0,0@0 / 0,0 / 0 / - / - / -",
    "D0,0@1 / 0,0 / 0 / - / -",                       # 開始タイルの向き
    "V0,0@0 / 0,0 / 0 / - / -",                       # 開始タイルの種類
    "D0,0@0 / 0 / 0 / - / -",
    "D0,0@0 / 0,-1 / 0 / - / -",
    "D0,0@0 / 0,0 / 1 / - / -",                       # 手番
    "D0,0@0 / 0,0 / 2 / - / -",
    "D0,0@0 / 0,0 / 0 / Y / -",
    "D0,0@0 / 0,0 / 0 / - / CC",                      # C は1枚
    "D0,0@0 / 0,0 / 0 / - / BBBBB",
    "D0,0@0 / 0,0 / 0 / # / -",                       # 終局でない
    "D0,0@0;V5,5@0 / 0,0 / 1 / - / -",                # 置けない配置
    "D0,0@0;V1,0@0+RS1 / 0,0 / 1 / - / -",            # 持ち主が置いた人と違う
    "D0,0@0;V1,0@0+RS0;E0,1@2;U-1,0@0+RE0 / 0,0 / 1 / - / -",  # 占有された道
    "D0,0@0;E0,1@2+CS0 / 0,0 / 1 / - / -",            # 完成した都市のミープルは盤に残れない
    "D0,0@0;C0,1@0 / 0,0 / 1 / C / -",                # C はもうない
    "D0,0@0;V1,0@0+RS / 0,0 / 1 / - / -",
    "D0,0@0 ; V1,0@0 / 0,0 / 1 / - / -",
])
def test_bad_cpn(text):
    with pytest.raises(ValueError):
        cc.from_cpn(text)


def test_cpn_with_scores_and_hand():
    g = cc.from_cpn("D0,0@0;V1,0@0+RS0;E0,1@2 / 12,8 / 0 / U / C")
    assert g.scores == (12, 8) and g.projected_scores()[0] >= 12
    assert g.phase == cc.AWAIT_MOVE and g.cur_type == L["U"]
    assert g.supply == (6, 7)
    assert sum(g.remaining) == 72 - 3 - 1 - 1


# ---- KIFU -----------------------------------------------------------------------


def _greedy_kifus(n: int, seed: int) -> list:
    return cc.kifus_from_bundle(cc.play_greedy_games(n, seed, 0.0, 2.5))


def test_kifu_text_round_trip_with_annotations():
    k = _greedy_kifus(1, 3)[0]
    k.headers = {"Player0": "Human", "Player1": "greedy", "Date": "2026-11-25T12:00:00+09:00", "Seed": "12345",
                 "Rules": "base72", "Event": "test", "Zzz": "extra"}
    k.moves[0].ms = 8123
    k.moves[1].comment = "winrate=0.53 nodes=800"
    k.moves[2].ms = 0
    k.moves[2].comment = "solved=win"
    text = cc.build_kifu_text(k)
    lines = text.splitlines()
    assert lines[:9] == ["Format: Carcassonne KIFU v1.0", "Players: 2", "Player0: Human", "Player1: greedy",
                         "Date: 2026-11-25T12:00:00+09:00", "Event: test", "Seed: 12345", "Rules: base72", "Zzz: extra"]
    assert lines[9:12] == ["", "Position: startpos", ""]
    assert re.match(r"^1\. P0 [A-X]:\S+ \[8123\]$", lines[12])
    assert re.match(r"^2\. P1 [A-X]:\S+ # winrate=0\.53 nodes=800$", lines[13])
    assert lines[-3:] == [f"Result: {k.result}", f"FinalScores: P0={k.final_scores[0]} P1={k.final_scores[1]}",
                          f"TotalMoves: {len(k.moves)}"]
    p = cc.parse_kifu_text(text)
    assert p == k
    assert cc.build_kifu_text(p) == text
    # 行頭の # は無視、空白の揺れも受ける
    noisy = text.replace("\n\nPosition", "\n# メモ\n\nPosition").replace("1. P0", "1.  P0")
    assert cc.parse_kifu_text(noisy) == k


def test_kifu_from_cpn_and_ongoing():
    g = cc.Game()
    cc.play_turns(g, "V:1,0@0+RS E:0,1@2")
    cpn = cc.to_cpn(g)
    g.draw(L["U"])
    m = int(g.legal_moves()[0])
    k = cc.Kifu(moves=[cc.KifuMove(0, [], L["U"], m)], result="ONGOING", final_scores=(0, 0), position=cpn)
    text = cc.build_kifu_text(k)
    assert f"Position: {cpn}" in text and f"1. P0 U:{cc.format_move(m, L['U'])}" in text and "TotalMoves: 1" in text
    assert cc.parse_kifu_text(text) == k
    assert cc.replay_kifu(k).player == 1
    # 手持ちのある CPN から
    held = cc.Kifu(moves=[cc.KifuMove(0, [], L["U"], m)], result="ONGOING", final_scores=(0, 0), position=cc.to_cpn(g))
    assert cc.parse_kifu_text(cc.build_kifu_text(held)) == held
    held.moves[0].draw = L["V"]
    with pytest.raises(ValueError):
        cc.build_kifu_text(held)
    k.result = "P1_WIN RESIGN"
    assert cc.parse_kifu_text(cc.build_kifu_text(k)) == k
    with pytest.raises(ValueError):
        cc.bundle_from_kifus([k])


def test_tie_is_p1_win():
    """同点の局の Result は P1_WIN。DRAW は書式の誤り。"""
    b = cc.play_greedy_games(300, seed=5, epsilon=0.3)
    ties = [i for i, (s0, s1) in enumerate(b["final_scores"].tolist()) if s0 == s1]
    assert ties
    kifus = cc.kifus_from_bundle(b)
    for i in ties:
        k = kifus[i]
        assert k.result == "P1_WIN"
        text = cc.build_kifu_text(k)
        assert cc.parse_kifu_text(text) == k
        for bad in ("DRAW", "P0_WIN", "DRAW TIME"):
            with pytest.raises(ValueError):
                cc.parse_kifu_text(text.replace("Result: P1_WIN", f"Result: {bad}"))


def test_bad_kifu():
    k = _greedy_kifus(1, 4)[0]
    text = cc.build_kifu_text(k)
    s0, s1 = k.final_scores
    winner = f"P{cc.replay_kifu(k).winner()}_WIN"
    other = "P1_WIN" if winner == "P0_WIN" else "P0_WIN"
    bad = [
        text.replace("Format: Carcassonne KIFU v1.0", "Format: Carcassonne KIFU v0.9"),
        text.replace("Players: 2", "Players: 3"),
        text.replace(f"FinalScores: P0={s0}", f"FinalScores: P0={s0 + 1}"),
        text.replace(f"Result: {winner}", f"Result: {other}"),
        text.replace(f"Result: {winner}", "Result: DRAW"),  # 引き分けはない（docs/RULES.md「勝敗」）
        text.replace(f"Result: {winner}", "Result: ONGOING"),
        text.replace(f"Result: {winner}", f"Result: {winner} TIME"),
        text.replace(f"TotalMoves: {len(k.moves)}", f"TotalMoves: {len(k.moves) + 1}"),
        text.replace("2. P1", "2. P0"),
        text.replace("2. P1", "3. P1"),
        text.replace("Position: startpos", "Position: nowhere"),
        "\n".join(line for line in text.splitlines() if not line.startswith("5. ")),
        re.sub(r"^1\. P0 ([A-X]):\S+", r"1. P0 \1:9,9@0", text, flags=re.M),
        text.replace("Result:", "Result"),
    ]
    for b in bad:
        assert b != text
        with pytest.raises(ValueError):
            cc.parse_kifu_text(b)
    k.final_scores = (s0 + 1, s1)
    with pytest.raises(ValueError):
        cc.build_kifu_text(k)


def test_bundle_kifu_round_trip():
    b = cc.play_greedy_games(400, 11, 0.05, [2.5, 0.0])
    assert len(b["discards"]) > 0
    kifus = cc.kifus_from_bundle(b)
    texts = [cc.build_kifu_text(k) for k in kifus]
    back = cc.bundle_from_kifus([cc.parse_kifu_text(t) for t in texts])
    for key in KEYS:
        assert back[key].dtype == b[key].dtype, key
        assert np.array_equal(back[key], b[key]), key
    assert any(" x" in t for t in texts)


def test_bad_bundle():
    b = cc.play_greedy_games(2, 3, 0.0, 2.5)
    b["final_scores"] = b["final_scores"].copy()
    b["final_scores"][1, 0] += 1
    with pytest.raises(ValueError):
        cc.kifus_from_bundle(b)


# ---- 基準データ -------------------------------------------------------------------


def test_reference_files_are_up_to_date():
    files = gen_ucp_reference.render()
    assert sorted(p.name for p in UCP.iterdir()) == sorted(files)
    for name, text in files.items():
        assert (UCP / name).read_text() == text, name


def test_reference_kifus_replay():
    kifus = sorted(UCP.glob("*.kifu"))
    assert len(kifus) >= 3
    any_discard = False
    for path in kifus:
        text = path.read_text()
        k = cc.parse_kifu_text(text)
        assert cc.build_kifu_text(k) == text
        g = cc.replay_kifu(k)
        assert g.phase == cc.OVER and g.scores == k.final_scores
        any_discard |= any(m.discards for m in k.moves)
    assert any_discard


def test_reference_positions():
    lines = (UCP / "positions.txt").read_text().splitlines()
    assert len(lines) > 100
    for line in lines:
        cpn, _, moves = line.partition("\t")
        g = cc.from_cpn(cpn)
        assert cc.to_cpn(g) == cpn
        want = moves.split() if moves else []
        got = [cc.format_move(m, g.cur_type) for m in g.legal_moves().tolist()] if g.phase == cc.AWAIT_MOVE else []
        assert got == want
