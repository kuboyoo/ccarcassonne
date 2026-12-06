"""タイル表（DESIGN §6-1）。"""

import importlib.util
import json
import re
from pathlib import Path

from conftest import DATA
from naive import CITY, FIELD, RAW, ROAD, ROT

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gen_tiles", ROOT / "tools" / "gen_tiles.py")
gen_tiles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_tiles)

REF = json.loads((DATA / "variants_reference.json").read_text())


def _header_array(name: str) -> list[int]:
    text = gen_tiles.HEADER.read_text()
    body = re.search(rf"\b{name}\[[^=]*= (\{{.*?\}});\n", text, re.S).group(1)
    return [int(v) for v in re.findall(r"-?\d+", body)]


def test_variants_match_reference():
    tb = gen_tiles.build()
    assert tb["start"] == REF["start"]
    assert [t["id"] for t in tb["types"]] == [t["id"] for t in REF["types"]]
    for mine, ref in zip(tb["types"], REF["types"]):
        assert mine["count"] == ref["count"]
        assert len(mine["variants"]) == len(ref["variants"]), mine["id"]
        for mv, rv in zip(mine["variants"], ref["variants"]):
            assert mv["pieces"] == rv["pieces"], mine["id"]
            assert mv["edges"] == rv["edges"]
            assert mv["side_piece"] == rv["side_piece"]
            assert mv["half_piece"] == rv["half_piece"]


def test_totals():
    tb = gen_tiles.build()
    assert sum(t["count"] for t in tb["types"]) == 72
    assert sum(t["count"] * len(t["variants"][0]["pieces"]) for t in tb["types"]) == 243
    assert max(len(v["pieces"]) for t in tb["types"] for v in t["variants"]) <= 8


def test_header_is_up_to_date():
    assert gen_tiles.HEADER.read_text() == gen_tiles.render()


def test_fit_matches_naive():
    fit = _header_array("FIT")
    fit_types = _header_array("FIT_TYPES")
    n = len(REF["types"])
    assert len(fit) == 256 * n and len(fit_types) == 256
    for req in range(256):
        types_bits = 0
        for ti, t in enumerate(REF["types"]):
            bits = 0
            for rot, v in enumerate(t["variants"]):
                if all((req >> (2 * s)) & 3 in (0, v["edges"][s]) for s in range(4)):
                    bits |= 1 << rot
            assert fit[req * n + ti] == bits, (req, ti)
            if bits:
                types_bits |= 1 << ti
        assert fit_types[req] == types_bits


def test_linked_occupancy_only_in_fields():
    """占有の判定の遅い道（docs/RULES.md「占有の判定」）が草原でだけ要ることを、タイル定義から確かめる。

    置く前の同じ未占有の地物に接する断片 a・b があり、b がさらに占有された別の地物に接するには、同じ種類の断片が
    1枚に2つ以上あり、b が2つ以上の辺（草原は半辺）に接する必要がある。"""
    possible = set()
    for t in range(len(RAW)):
        for r in range(4):
            pieces = ROT[t][r][0]
            for kind, edges in ((CITY, 1), (ROAD, 1), (FIELD, 2)):
                same = [p for p in pieces if p[0] == kind]
                if len(same) >= 2 and any(len(p[edges]) >= 2 for p in same):
                    possible.add(kind)
    assert possible == {FIELD}
