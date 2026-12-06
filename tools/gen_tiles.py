"""data/tiles.json から include/ccarcassonne/tiles_generated.h を作る（docs/DESIGN.md §3）。

回転の正規化（断片の並び）は carcassonne-research の tiles.py と同じ規則:
都市（辺の昇順）→ 道（辺の昇順）→ 草原（半辺の昇順）→ 修道院。回転で同じ形になる向きは除く。

    python tools/gen_tiles.py           # ヘッダを書き出す
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TILES_JSON = ROOT / "data" / "tiles.json"
HEADER = ROOT / "include" / "ccarcassonne" / "tiles_generated.h"

CITY, ROAD, FIELD, MONASTERY = 1, 2, 3, 4  # 辺の種別は CITY/ROAD/FIELD と同じ値（0 は要求なし）
MAX_PIECES = 8
NUM_SLOTS = 14


def _rotate(raw: dict, r: int) -> dict:
    def rs(s: int) -> int:
        return (s + r) % 4

    def rh(h: int) -> int:
        return rs(h // 2) * 2 + h % 2

    cities = [{"sides": sorted(rs(s) for s in c["sides"]), "pennant": c["pennant"]} for c in raw["cities"]]
    order = sorted(range(len(cities)), key=lambda i: cities[i]["sides"])
    remap = {old: new for new, old in enumerate(order)}
    cities = [cities[i] for i in order]
    roads = sorted(sorted(rs(s) for s in road) for road in raw["roads"])
    fields = sorted(
        (
            {"halves": sorted(rh(h) for h in f["halves"]), "cities": sorted(remap[c] for c in f["cities"])}
            for f in raw["fields"]
        ),
        key=lambda f: f["halves"],
    )
    return {"monastery": raw["monastery"], "cities": cities, "roads": roads, "fields": fields}


def _pieces(d: dict) -> list[dict]:
    """断片の一覧（kind, sides, halves, pennant, city_adj）。city_adj は都市断片の番号。"""
    out = [{"kind": CITY, "sides": c["sides"], "halves": [], "pennant": c["pennant"], "city_adj": []} for c in d["cities"]]
    out += [{"kind": ROAD, "sides": r, "halves": [], "pennant": False, "city_adj": []} for r in d["roads"]]
    out += [{"kind": FIELD, "sides": [], "halves": f["halves"], "pennant": False, "city_adj": f["cities"]} for f in d["fields"]]
    if d["monastery"]:
        out.append({"kind": MONASTERY, "sides": [], "halves": [], "pennant": False, "city_adj": []})
    return out


def slot_of(p: dict) -> int:
    if p["kind"] in (CITY, ROAD):
        return 1 + min(p["sides"])
    if p["kind"] == FIELD:
        return 5 + min(p["halves"])
    return 13


def edges_of(pieces: list[dict]) -> list[int]:
    edges = [FIELD] * 4
    for p in pieces:
        for s in p["sides"]:
            edges[s] = p["kind"]
    return edges


def side_piece(pieces: list[dict]) -> list[int]:
    out = [-1] * 4
    for i, p in enumerate(pieces):
        for s in p["sides"]:
            out[s] = i
    return out


def half_piece(pieces: list[dict]) -> list[int]:
    out = [-1] * 8
    for i, p in enumerate(pieces):
        for h in p["halves"]:
            out[h] = i
    return out


def build() -> dict:
    """タイル表を Python のデータで返す。types[t]["variants"][rot]["pieces"]。"""
    data = json.loads(TILES_JSON.read_text(encoding="utf-8"))
    types = []
    for raw in data["tiles"]:
        seen: dict[str, list[dict]] = {}
        for r in range(4):
            d = _rotate(raw, r)
            seen.setdefault(json.dumps(d, sort_keys=True), _pieces(d))
        variants = [
            {"pieces": ps, "edges": edges_of(ps), "side_piece": side_piece(ps), "half_piece": half_piece(ps)}
            for ps in seen.values()
        ]
        types.append({"id": raw["id"], "letter": raw["letter"], "count": raw["count"], "variants": variants})
    start = [t["id"] for t in types].index(data["start_tile"])
    return {"types": types, "start": start}


NUM_SYMS = 8


def sym_side(d: int, sym: int) -> int:
    """盤の対称 sym（時計回りに90度を sym&3 回、sym&4 なら左右反転）で辺 d が移る先。"""
    d = (d + (sym & 3)) % 4
    return (4 - d) % 4 if sym & 4 else d


def sym_half(h: int, sym: int) -> int:
    d, k = divmod(h, 2)
    return sym_side(d, sym) * 2 + (1 - k if sym & 4 else k)


def _shape(pieces: list[dict], sym: int) -> frozenset:
    """sym をかけた断片の集合（向きの番号に依らない比較用）。"""
    cities = [frozenset(sym_side(s, sym) for s in p["sides"]) for p in pieces if p["kind"] == CITY]
    return frozenset(
        (
            p["kind"],
            frozenset(sym_side(s, sym) for s in p["sides"]),
            frozenset(sym_half(h, sym) for h in p["halves"]),
            p["pennant"],
            frozenset(cities[c] for c in p["city_adj"]),
        )
        for p in pieces
    )


def symmetries(types: list[dict]) -> dict:
    """[type][sym] の種類、[type][rot][sym] の回転、[type][rot][sym][slot] の slot（無効は -1）。"""
    where = {_shape(v["pieces"], 0): (t, r) for t, ty in enumerate(types) for r, v in enumerate(ty["variants"])}
    sym_type = [[0] * NUM_SYMS for _ in types]
    sym_rot = [[[0] * NUM_SYMS for _ in range(4)] for _ in types]
    sym_slot = [[[[-1] * NUM_SLOTS for _ in range(NUM_SYMS)] for _ in range(4)] for _ in types]
    for t, ty in enumerate(types):
        for r, v in enumerate(ty["variants"]):
            for sym in range(NUM_SYMS):
                t2, r2 = where[_shape(v["pieces"], sym)]  # タイル集合は対称で閉じている
                assert r == 0 or sym_type[t][sym] == t2
                sym_type[t][sym], sym_rot[t][r][sym] = t2, r2
                slots = sym_slot[t][r][sym]
                slots[0] = 0
                for p in v["pieces"]:
                    moved = {**p, "sides": [sym_side(s, sym) for s in p["sides"]],
                             "halves": [sym_half(h, sym) for h in p["halves"]]}
                    slots[slot_of(p)] = slot_of(moved)
    for t, ty in enumerate(types):
        assert types[sym_type[t][4]]["count"] == ty["count"]  # 反転で移る種類どうしの枚数が等しい
    return {"type": sym_type, "rot": sym_rot, "slot": sym_slot}


def fit_rots(req: int, variants: list[dict]) -> int:
    bits = 0
    for rot, v in enumerate(variants):
        if all((req >> (2 * s)) & 3 in (0, v["edges"][s]) for s in range(4)):
            bits |= 1 << rot
    return bits


def _arr(x) -> str:
    if isinstance(x, list):
        return "{" + ", ".join(_arr(e) for e in x) + "}"
    return str(int(x))


def render() -> str:
    tb = build()
    types = tb["types"]
    n = len(types)

    def per_variant(f, default):
        return [[f(t["variants"][r]) if r < len(t["variants"]) else default for r in range(4)] for t in types]

    def per_piece(f, default):
        return per_variant(
            lambda v: [f(v["pieces"][i]) if i < len(v["pieces"]) else default for i in range(MAX_PIECES)],
            [default] * MAX_PIECES,
        )

    def slot_piece(v):
        out = [-1] * NUM_SLOTS
        for i, p in enumerate(v["pieces"]):
            out[slot_of(p)] = i
        return out

    def mon_piece(v):
        return next((i for i, p in enumerate(v["pieces"]) if p["kind"] == MONASTERY), -1)

    fit = [[fit_rots(req, t["variants"]) for t in types] for req in range(256)]
    sym = symmetries(types)
    assert all(row == tb["start"] for row in sym["type"][tb["start"]])
    fit_types = [sum(1 << ti for ti in range(n) if fit[req][ti]) for req in range(256)]
    total_pieces = sum(t["count"] * len(t["variants"][0]["pieces"]) for t in types)
    letters = "".join(t["letter"] for t in types)
    assert sorted(letters) == [chr(ord("A") + i) for i in range(n)]

    lines = [
        "// 生成物。手で編集しない（tools/gen_tiles.py で作り直す）。",
        "#pragma once",
        "#include <cstdint>",
        "",
        "namespace ccarcassonne {",
        "",
        f"constexpr int NUM_TYPES = {n};",
        f"constexpr int START_TYPE = {tb['start']};",
        f"constexpr int MAX_PIECES = {MAX_PIECES};",
        f"constexpr int NUM_SLOTS = {NUM_SLOTS};",
        f"constexpr int TOTAL_TILES = {sum(t['count'] for t in types)};",
        f"constexpr int TOTAL_PIECES = {total_pieces};",
        f"constexpr int MONASTERY_TILES = {sum(t['count'] for t in types if any(p['kind'] == MONASTERY for p in t['variants'][0]['pieces']))};",
        "enum Kind : uint8_t { CITY = 1, ROAD = 2, FIELD = 3, MONASTERY = 4 };",
        "",
        "// " + " ".join(f"{i}:{t['id']}" for i, t in enumerate(types)),
        f"constexpr uint8_t TYPE_COUNT[{n}] = {_arr([t['count'] for t in types])};",
        f"constexpr uint8_t NUM_ROT[{n}] = {_arr([len(t['variants']) for t in types])};",
        "// UCP の種類の記号（docs/PROTOCOL.md §2.2）",
        f'constexpr char TYPE_LETTERS[{n + 1}] = "{letters}";',
        "",
        "// [type][rot]",
        f"constexpr uint8_t EDGES[{n}][4] = {_arr(per_variant(lambda v: sum(e << (2 * s) for s, e in enumerate(v['edges'])), 0))};",
        f"constexpr uint8_t NUM_PIECES[{n}][4] = {_arr(per_variant(lambda v: len(v['pieces']), 0))};",
        f"constexpr int8_t SIDE_PIECE[{n}][4][4] = {_arr(per_variant(lambda v: v["side_piece"], [-1] * 4))};",
        f"constexpr int8_t HALF_PIECE[{n}][4][8] = {_arr(per_variant(lambda v: v["half_piece"], [-1] * 8))};",
        f"constexpr int8_t SLOT_PIECE[{n}][4][{NUM_SLOTS}] = {_arr(per_variant(slot_piece, [-1] * NUM_SLOTS))};",
        f"constexpr int8_t MONASTERY_PIECE[{n}][4] = {_arr(per_variant(mon_piece, -1))};",
        "// 草原の断片のビット（占有の判定の遅い道。docs/DESIGN.md「合法手生成」）",
        f"constexpr uint8_t FIELD_PIECES[{n}][4] = {_arr(per_variant(lambda v: sum(1 << i for i, p in enumerate(v['pieces']) if p['kind'] == FIELD), 0))};",
        "",
        "// [type][rot][piece]",
        f"constexpr uint8_t KIND[{n}][4][{MAX_PIECES}] = {_arr(per_piece(lambda p: p['kind'], 0))};",
        f"constexpr uint8_t SIDE_MASK[{n}][4][{MAX_PIECES}] = {_arr(per_piece(lambda p: sum(1 << s for s in p['sides']), 0))};",
        f"constexpr uint8_t HALF_MASK[{n}][4][{MAX_PIECES}] = {_arr(per_piece(lambda p: sum(1 << h for h in p['halves']), 0))};",
        f"constexpr uint8_t PENNANT[{n}][4][{MAX_PIECES}] = {_arr(per_piece(lambda p: p['pennant'], 0))};",
        f"constexpr uint8_t CITY_ADJ[{n}][4][{MAX_PIECES}] = {_arr(per_piece(lambda p: sum(1 << c for c in p['city_adj']), 0))};",
        f"constexpr uint8_t SLOT[{n}][4][{MAX_PIECES}] = {_arr(per_piece(slot_of, 0))};",
        "",
        f"// 盤の対称 sym（0〜{NUM_SYMS - 1}。docs/OBSERVATION.md「対称」）",
        f"constexpr int NUM_SYMS = {NUM_SYMS};",
        f"constexpr uint8_t SYM_TYPE[{n}][{NUM_SYMS}] = {_arr(sym['type'])};",
        f"constexpr uint8_t SYM_ROT[{n}][4][{NUM_SYMS}] = {_arr(sym['rot'])};",
        f"constexpr int8_t SYM_SLOT[{n}][4][{NUM_SYMS}][{NUM_SLOTS}] = {_arr(sym['slot'])};",
        "",
        "// [req][type]: 置ける回転のビット。req は辺ごと2bit（0 は要求なし）",
        f"constexpr uint8_t FIT[256][{n}] = {_arr(fit)};",
        "// [req]: 置ける回転が1つ以上ある種類のビット",
        f"constexpr uint32_t FIT_TYPES[256] = {_arr(fit_types)};",
        "",
        "}  // namespace ccarcassonne",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    HEADER.write_text(render(), encoding="utf-8")
    print(f"wrote {HEADER}")
