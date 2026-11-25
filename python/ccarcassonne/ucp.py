"""UCP の表記と棋譜（docs/PROTOCOL.md）。手・引き・CPN・Carcassonne KIFU v1.0 の読み書きと、棋譜の束との相互変換。

表記は常に盤の対称をかけない向き（sym = 0）。不正な入力はすべて ValueError。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ._core import AWAIT_MOVE, OVER, TYPE_LETTERS, Game, pack_move, tile_table, unpack_move

_TABLE = {k: v.tolist() for k, v in tile_table().items()}
_COUNT, _NUM_ROT, _NUM_PIECES = _TABLE["count"], _TABLE["num_rot"], _TABLE["num_pieces"]
_KIND, _SIDE_MASK, _HALF_MASK, _SLOT = _TABLE["kind"], _TABLE["side_mask"], _TABLE["half_mask"], _TABLE["slot"]
_CITY, _ROAD, _FIELD, _MONASTERY = 1, 2, 3, 4
_KIND_LETTER = {_CITY: "C", _ROAD: "R", _FIELD: "F", _MONASTERY: "M"}
SIDES = "NESW"
HALVES = ("NNW", "NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW")
_LETTER_TYPE = {c: t for t, c in enumerate(TYPE_LETTERS)}
_MAX_COORD = 71

_INT = r"(?:-?[1-9]\d*|0)"
_MEEPLE = r"(?:C[NESW]|R[NESW]|F(?:" + "|".join(HALVES) + r")|M)"
_MOVE = re.compile(rf"({_INT}),({_INT})@([0-3])(?:\+({_MEEPLE}))?")
_MOVE_TEXT = rf"{_INT},{_INT}@[0-3](?:\+{_MEEPLE})?"
_DISCARD_TOKEN = re.compile(r"x([A-X])")
_DRAW_TOKEN = re.compile(r"([A-X])(?::(.+))?")
_CPN_TILE = re.compile(rf"([A-X])({_MOVE_TEXT})([01]?)")
_FORMAT = "Carcassonne KIFU v1.0"
_HEADER_ORDER = ("Player0", "Player1", "Date", "Event", "Round", "Seed", "Rules", "TimeControl")
_RESULT = re.compile(r"(P0_WIN|P1_WIN|DRAW|ONGOING)(?: (TIME|RESIGN))?")


def _fail(msg: str):
    raise ValueError(msg)


def _type_of(letter: str) -> int:
    t = _LETTER_TYPE.get(letter)
    return _fail(f"種類の記号ではない: {letter!r}") if t is None else t


def _check_type(type: int) -> None:
    if not 0 <= type < len(TYPE_LETTERS):
        _fail(f"種類の番号が範囲外: {type}")


def _letters(types) -> list[str]:
    return sorted(TYPE_LETTERS[t] for t in types)


# ---- 手と引き（§2.3・§2.4）---------------------------------------------------------


def format_move(move: int, type: int) -> str:
    """種類 type のタイルを置く手 move（packed 整数）の正準形。"""
    _check_type(type)
    x, y, rot, slot = unpack_move(move)
    if move >> 22 or rot >= _NUM_ROT[type]:
        _fail(f"この種類の手ではない: {move}")
    text = f"{x},{y}@{rot}"
    if slot == 0:
        return text
    p = next((p for p in range(_NUM_PIECES[type][rot]) if _SLOT[type][rot][p] == slot), None)
    if p is None:
        _fail(f"この種類の手ではない: {move}")
    kind = _KIND[type][rot][p]
    pos = SIDES[slot - 1] if kind in (_CITY, _ROAD) else HALVES[slot - 5] if kind == _FIELD else ""
    return f"{text}+{_KIND_LETTER[kind]}{pos}"


def parse_move(text: str, type: int) -> int:
    """手の表記を、種類 type のタイルを置く packed 整数（正準形）へ直す。合法かどうかは見ない。"""
    _check_type(type)
    m = _MOVE.fullmatch(text)
    if not m:
        _fail(f"手の書式の誤り: {text!r}")
    x, y = int(m[1]), int(m[2])
    if abs(x) > _MAX_COORD or abs(y) > _MAX_COORD:
        _fail(f"マスが範囲外: {text!r}")
    rot = int(m[3]) % _NUM_ROT[type]
    meeple = m[4]
    if meeple is None:
        return pack_move(x, y, rot, 0)
    kind = {"C": _CITY, "R": _ROAD, "F": _FIELD, "M": _MONASTERY}[meeple[0]]
    if kind == _FIELD:
        side_bit, half_bit = 0, 1 << HALVES.index(meeple[1:])
    elif kind == _MONASTERY:
        side_bit, half_bit = 0, 0
    else:
        side_bit, half_bit = 1 << SIDES.index(meeple[1:]), 0
    for p in range(_NUM_PIECES[type][rot]):
        if _KIND[type][rot][p] != kind:
            continue
        if kind == _MONASTERY or _SIDE_MASK[type][rot][p] & side_bit or _HALF_MASK[type][rot][p] & half_bit:
            return pack_move(x, y, rot, _SLOT[type][rot][p])
    return _fail(f"その位置にその地物はない: {text!r}（{TYPE_LETTERS[type]}）")


def format_turn(discards, draw: int, move: int | None = None) -> str:
    """1手番の列 `{x<種類>} <種類>[:<手>]`（捨ては記号の昇順）。"""
    _check_type(draw)
    head = [f"x{c}" for c in _letters(discards)]
    last = TYPE_LETTERS[draw] if move is None else f"{TYPE_LETTERS[draw]}:{format_move(move, draw)}"
    return " ".join(head + [last])


def parse_turn(text: str) -> tuple[list[int], int, int | None]:
    """1手番の列を (捨てた種類（種類番号の昇順）, 引いた種類, 手か None) へ直す。"""
    tokens = text.split()
    if not tokens:
        _fail("手番の列が空")
    discards = []
    for tok in tokens[:-1]:
        m = _DISCARD_TOKEN.fullmatch(tok)
        if not m:
            _fail(f"捨ての書式の誤り: {tok!r}")
        discards.append(_type_of(m[1]))
    m = _DRAW_TOKEN.fullmatch(tokens[-1])
    if not m:
        _fail(f"引きの書式の誤り: {tokens[-1]!r}")
    draw = _type_of(m[1])
    return sorted(discards), draw, None if m[2] is None else parse_move(m[2], draw)


def play_turns(game: Game, text: str) -> None:
    """`position ... moves <列>` の列で game を進める（検証つき）。最後のトークンだけ `<種類>` 単独（引いて手に持つ）を許す。"""
    tokens = text.split()
    for i, tok in enumerate(tokens):
        if m := _DISCARD_TOKEN.fullmatch(tok):
            game.discard(_type_of(m[1]))
            continue
        m = _DRAW_TOKEN.fullmatch(tok)
        if not m:
            _fail(f"手番の列の書式の誤り: {tok!r}")
        t = _type_of(m[1])
        if m[2] is None and i != len(tokens) - 1:
            _fail(f"手のない引きは列の最後だけ: {tok!r}")
        game.draw(t)
        if m[2] is not None:
            game.apply(parse_move(m[2], t))


# ---- CPN（§3）------------------------------------------------------------------


def _format_cpn(tiles, scores, player: int, hand: str, discards: list[str]) -> str:
    """tiles は (type, move, owner か None) の列。"""
    placed = ";".join(
        f"{TYPE_LETTERS[t]}{format_move(m, t)}{'' if owner is None else owner}" for t, m, owner in tiles
    )
    return f"{placed} / {scores[0]},{scores[1]} / {player} / {hand} / {''.join(sorted(discards)) or '-'}"


def to_cpn(game: Game) -> str:
    """局面の CPN（正準形）。"""
    meeples = {(x, y): (p, slot) for p, x, y, slot in game.meeples().tolist()}
    tiles, placed = [], [0] * len(TYPE_LETTERS)
    for x, y, t, rot in game.tiles().tolist():
        owner, slot = meeples.get((x, y), (None, 0))
        tiles.append((t, pack_move(x, y, rot, slot), owner))
        placed[t] += 1
    if game.phase == OVER:
        hand = "#"
    elif game.phase == AWAIT_MOVE:
        hand = TYPE_LETTERS[game.cur_type]
        placed[game.cur_type] += 1
    else:
        hand = "-"
    rem = game.remaining
    discards = [TYPE_LETTERS[t] for t in range(len(TYPE_LETTERS)) for _ in range(_COUNT[t] - placed[t] - rem[t])]
    return _format_cpn(tiles, game.scores, game.player, hand, discards)


def from_cpn(text: str) -> Game:
    """CPN から局面を作る。書き出し直した CPN が入力の正準形と一致しなければ ValueError。"""
    fields = [f.strip() for f in text.split("/")]
    if len(fields) != 5:
        _fail(f"CPN の欄の数が5ではない: {text!r}")
    f_tiles, f_scores, f_player, f_hand, f_discards = fields
    tiles, rows = [], []
    for i, item in enumerate(f_tiles.split(";")):
        m = _CPN_TILE.fullmatch(item)
        if not m or ("+" in m[2]) != bool(m[3]):
            _fail(f"置いたタイルの書式の誤り: {item!r}")
        t = _type_of(m[1])
        move = parse_move(m[2], t)
        owner = int(m[3]) if m[3] else None
        if owner is not None and owner != (i - 1) % 2:
            _fail(f"ミープルの持ち主が置いたプレイヤーと違う: {item!r}")
        tiles.append((t, move, owner))
        x, y, rot, slot = unpack_move(move)
        rows.append((x, y, t, rot, slot))
    ms = re.fullmatch(rf"({_INT}),({_INT})", f_scores)
    if not ms or int(ms[1]) < 0 or int(ms[2]) < 0:
        _fail(f"得点の書式の誤り: {f_scores!r}")
    scores = (int(ms[1]), int(ms[2]))
    if f_player not in ("0", "1"):
        _fail(f"手番の書式の誤り: {f_player!r}")
    if f_hand == "#":
        hand = -2
    elif f_hand == "-":
        hand = -1
    elif len(f_hand) == 1:
        hand = _type_of(f_hand)
    else:
        _fail(f"手持ちの書式の誤り: {f_hand!r}")
    if not f_discards:
        _fail("捨て札の欄が空（なければ -）")
    discards = [] if f_discards == "-" else [_type_of(c) for c in f_discards]
    counts = np.bincount(np.array(discards, np.int32), minlength=len(TYPE_LETTERS)).astype(np.int32)
    game = Game.from_public(np.array(rows, np.int32).reshape(-1, 5), scores, counts, hand)
    canon = _format_cpn(tiles, scores, int(f_player), f_hand, _letters(discards))
    got = to_cpn(game)
    if got != canon:
        _fail(f"CPN が局面と合わない: {canon!r}（置き直すと {got!r}）")
    return game


# ---- 棋譜（§5）-----------------------------------------------------------------


@dataclass
class KifuMove:
    """着手の1行。discards は種類番号の昇順、move は packed 整数。ms はその決定の時間（ミリ秒）。"""

    player: int
    discards: list[int]
    draw: int
    move: int
    ms: int | None = None
    comment: str = ""


@dataclass
class Kifu:
    """Carcassonne KIFU v1.0 の1局。headers は Format・Players 以外のキー、position は startpos か CPN。"""

    moves: list[KifuMove]
    result: str
    final_scores: tuple[int, int]
    headers: dict[str, str] = field(default_factory=dict)
    position: str = "startpos"


def replay_kifu(kifu: Kifu) -> Game:
    """着手を検証しながら再生し、Result・FinalScores を照合して最後の局面を返す。"""
    g = Game() if kifu.position == "startpos" else from_cpn(kifu.position)
    for i, mv in enumerate(kifu.moves, 1):
        if g.phase == OVER:
            _fail(f"{i}手目: 終局の後の手")
        if mv.player != g.player:
            _fail(f"{i}手目: 手番は P{g.player}")
        if g.phase == AWAIT_MOVE:  # CPN の手持ち
            if mv.discards or mv.draw != g.cur_type:
                _fail(f"{i}手目: 手持ちは {TYPE_LETTERS[g.cur_type]}")
        else:
            for d in mv.discards:
                g.discard(d)
            g.draw(mv.draw)
        if not g.is_legal(mv.move):
            _fail(f"{i}手目: 不正な手 {format_move(mv.move, mv.draw)}")
        g.apply(mv.move)
    m = _RESULT.fullmatch(kifu.result)
    if not m:
        _fail(f"Result の書式の誤り: {kifu.result!r}")
    over = g.phase == OVER
    if m[2] is not None or m[1] == "ONGOING":
        if over or (m[2] is not None and m[1] == "DRAW"):
            _fail(f"Result が局面と合わない: {kifu.result!r}")
    else:
        s0, s1 = g.scores
        if not over or m[1] != ("P0_WIN" if s0 > s1 else "P1_WIN" if s1 > s0 else "DRAW"):
            _fail(f"Result が局面と合わない: {kifu.result!r}")
    if tuple(kifu.final_scores) != g.scores:
        _fail(f"FinalScores が再生した得点 {g.scores} と違う")
    return g


def build_kifu_text(kifu: Kifu) -> str:
    """棋譜のテキスト（再生して照合してから書く）。"""
    replay_kifu(kifu)
    for k, v in kifu.headers.items():
        if k in ("Format", "Players") or not re.fullmatch(r"[A-Za-z0-9_]+", k) or "\n" in v:
            _fail(f"ヘッダの誤り: {k!r}")
    keys = [k for k in _HEADER_ORDER if k in kifu.headers] + [k for k in kifu.headers if k not in _HEADER_ORDER]
    lines = [f"Format: {_FORMAT}", "Players: 2"] + [f"{k}: {kifu.headers[k]}" for k in keys]
    lines += ["", f"Position: {kifu.position}", ""]
    for i, mv in enumerate(kifu.moves, 1):
        line = f"{i}. P{mv.player} {format_turn(mv.discards, mv.draw, mv.move)}"
        if mv.ms is not None:
            line += f" [{mv.ms}]"
        if mv.comment:
            line += f" # {mv.comment}"
        lines.append(line)
    s0, s1 = kifu.final_scores
    lines += ["", f"Result: {kifu.result}", f"FinalScores: P0={s0} P1={s1}", f"TotalMoves: {len(kifu.moves)}"]
    return "\n".join(lines) + "\n"


def parse_kifu_text(text: str) -> Kifu:
    """棋譜のテキストを読み、再生して照合する。"""
    headers: dict[str, str] = {}
    position = None
    moves: list[KifuMove] = []
    tail: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if position is None:
            m = re.fullmatch(r"([A-Za-z0-9_]+):\s*(.*)", line)
            if not m:
                _fail(f"ヘッダの書式の誤り: {line!r}")
            if m[1] == "Position":
                position = m[2]
            else:
                headers[m[1]] = m[2]
            continue
        m = re.fullmatch(r"(\d+)\.\s+P([01])\s+(.*)", line)
        if m and not tail:
            if int(m[1]) != len(moves) + 1:
                _fail(f"手数の誤り: {line!r}")
            body, _, comment = m[3].partition("#")
            tokens = body.split()
            ms = None
            if tokens and (mt := re.fullmatch(r"\[(\d+)\]", tokens[-1])):
                ms = int(mt[1])
                tokens.pop()
            discards, draw, move = parse_turn(" ".join(tokens))
            if move is None:
                _fail(f"着手に手がない: {line!r}")
            moves.append(KifuMove(int(m[2]), discards, draw, move, ms, comment.strip()))
            continue
        m = re.fullmatch(r"(Result|FinalScores|TotalMoves):\s*(.*)", line)
        if not m or m[1] in tail:
            _fail(f"着手か結果の書式の誤り: {line!r}")
        tail[m[1]] = m[2]
    if headers.pop("Format", None) != _FORMAT or headers.pop("Players", None) != "2":
        _fail(f"Format: {_FORMAT} と Players: 2 が要る")
    if position is None or set(tail) != {"Result", "FinalScores", "TotalMoves"}:
        _fail("Position・Result・FinalScores・TotalMoves が要る")
    ms = re.fullmatch(rf"P0=({_INT}) P1=({_INT})", tail["FinalScores"])
    if not ms:
        _fail(f"FinalScores の書式の誤り: {tail['FinalScores']!r}")
    if tail["TotalMoves"] != str(len(moves)):
        _fail(f"TotalMoves が着手の数 {len(moves)} と違う")
    kifu = Kifu(moves, tail["Result"], (int(ms[1]), int(ms[2])), headers, position)
    replay_kifu(kifu)
    return kifu


# ---- 棋譜の束との相互変換（§5.6）---------------------------------------------------


def kifus_from_bundle(games: dict) -> list[Kifu]:
    """棋譜の束（docs/OBSERVATION.md「API」）を1局ずつの Kifu にする（再生して照合する）。"""
    draws, discards, moves = (np.asarray(games[k]).tolist() for k in ("draws", "discards", "moves"))
    do, go = np.asarray(games["discard_offsets"]).tolist(), np.asarray(games["game_offsets"]).tolist()
    finals = np.asarray(games["final_scores"]).reshape(-1, 2).tolist()
    out = []
    for i, (s0, s1) in enumerate(finals):
        mv = [KifuMove(k % 2, sorted(discards[do[j]:do[j + 1]]), draws[j], moves[j])
              for k, j in enumerate(range(go[i], go[i + 1]))]
        k = Kifu(mv, "P0_WIN" if s0 > s1 else "P1_WIN" if s1 > s0 else "DRAW", (s0, s1), {"Rules": "base72"})
        replay_kifu(k)
        out.append(k)
    return out


def bundle_from_kifus(kifus: list[Kifu]) -> dict:
    """`Position: startpos` で終局まで打った Kifu の列を棋譜の束にする。"""
    draws, discards, offsets, moves, game_offsets, finals = [], [], [0], [], [0], []
    for k in kifus:
        if k.position != "startpos" or replay_kifu(k).phase != OVER:
            _fail("束にできるのは startpos から終局まで打った局だけ")
        for mv in k.moves:
            draws.append(mv.draw)
            discards += sorted(mv.discards)
            offsets.append(len(discards))
            moves.append(mv.move)
        game_offsets.append(len(moves))
        finals.append(k.final_scores)
    return {
        "draws": np.array(draws, np.uint8),
        "discards": np.array(discards, np.uint8),
        "discard_offsets": np.array(offsets, np.int32),
        "moves": np.array(moves, np.uint32),
        "game_offsets": np.array(game_offsets, np.int32),
        "final_scores": np.array(finals, np.int16).reshape(-1, 2),
    }


__all__ = [
    "Kifu",
    "KifuMove",
    "bundle_from_kifus",
    "build_kifu_text",
    "format_move",
    "format_turn",
    "from_cpn",
    "kifus_from_bundle",
    "parse_kifu_text",
    "parse_move",
    "parse_turn",
    "play_turns",
    "replay_kifu",
    "to_cpn",
]
