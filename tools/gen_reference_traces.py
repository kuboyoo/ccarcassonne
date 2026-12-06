"""carcassonne-research の Python エンジンで基準の棋譜とタイル表を作る（docs/DESIGN.md §6-3）。

    python tools/gen_reference_traces.py [--research ../carcassonne-research]

書き出すもの（tests/data/）:
- variants_reference.json: 参照の全 Variant の中身
- traces_full.jsonl.gz: 合法手の全一覧つき30局
- traces_hash.jsonl.gz: 合法手はハッシュだけの1,000局
ミープルを置く確率は 0.3 と 0.9 を半数ずつ。先方の合法手の判定は規則より緩い（docs/RULES.md「占有の判定」）ので、
先方のエンジンでタイルだけ置いた後に断片の地物にミープルがいる手を先方自身の状態で除き、除いた集合を基準とし、
手もそこから選ぶ。除いた手は excluded（全一覧の局）・n_excluded（ハッシュの局）に記録する。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from array import array
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "data"
KINDS = {"C": 1, "R": 2, "F": 3, "M": 4}


def pack_move(x: int, y: int, rot: int, slot: int) -> int:
    cell = ((y + 128) << 8) | (x + 128)
    return (cell << 6) | (rot << 4) | slot


def slot_of(piece) -> int:
    if piece.kind in ("C", "R"):
        return 1 + min(piece.sides)
    if piece.kind == "F":
        return 5 + min(piece.halves)
    return 13


def legal_hash(moves: list[int]) -> str:
    return hashlib.blake2b(array("I", sorted(moves)).tobytes(), digest_size=8).hexdigest()


def variants_reference(ts) -> dict:
    return {
        "start": ts.start,
        "types": [
            {
                "id": t.id,
                "count": t.count,
                "variants": [
                    {
                        "pieces": [
                            {
                                "kind": KINDS[p.kind],
                                "sides": list(p.sides),
                                "halves": list(p.halves),
                                "pennant": p.pennant,
                                "city_adj": list(p.city_adj),
                            }
                            for p in v.pieces
                        ],
                        "edges": [KINDS[e] for e in v.edges],
                        "side_piece": [-1 if i is None else i for i in v.side_piece],
                        "half_piece": [-1 if i is None else i for i in v.half_piece],
                    }
                    for v in t.variants
                ],
            }
            for t in ts.types
        ],
    }


def play(args: tuple[int, float, bool]) -> dict:
    """先方の Python エンジンで1局。先方の合法手から、規則では置けない手を先方自身の状態で除いた集合で打つ。"""
    from carcassonne.state import Move, State

    seed, meeple_prob, full = args
    s = State.new_game(seed)
    rng = random.Random(seed * 7919 + 1)

    def packed(m) -> int:
        v = s.ts.types[s.current].variants[m.variant]
        return pack_move(m.x, m.y, m.variant, 0 if m.piece is None else slot_of(v.pieces[m.piece]))

    def taken_pieces(x: int, y: int, vi: int) -> set[int]:
        """先方のエンジンでタイルだけ置いた後、地物にミープルがいる断片（docs/RULES.md「占有の判定」）。"""
        c = s.copy()
        c._put_tile((x, y), c.current, vi)
        return {pi for pi, n in enumerate(c.tile_nodes[(x, y)]) if any(c.meeples[c._find(n)])}

    game = {"seed": seed, "meeple_prob": meeple_prob, "disc": list(s.discarded), "draw": s.current, "steps": []}
    while not s.over:
        taken = {(x, y, vi): taken_pieces(x, y, vi) for x, y, vi in s.placements()}
        legal, excluded = [], []
        for m in s.legal_moves():
            (excluded if m.piece in taken[(m.x, m.y, m.variant)] else legal).append(m)
        # 配置は一様、ミープルは確率 meeple_prob で置ける断片から一様（先方の random_move と同じ形）
        x, y, vi = rng.choice(sorted(taken))
        free = [m.piece for m in legal if (m.x, m.y, m.variant) == (x, y, vi) and m.piece is not None]
        piece = rng.choice(free) if free and rng.random() < meeple_prob else None
        m = Move(x, y, vi, piece)
        move = packed(m)
        legal_packed = [packed(m) for m in legal]
        excluded_packed = sorted(packed(m) for m in excluded)
        nd = len(s.discarded)
        s.apply(m)
        step = {"move": move}
        if full:
            step["legal"] = sorted(legal_packed)
            step["excluded"] = excluded_packed
        else:
            step["n_legal"] = len(legal_packed)
            step["legal_hash"] = legal_hash(legal_packed)
            step["n_excluded"] = len(excluded_packed)
        step.update(
            scores=list(s.scores),
            supply=list(s.supply),
            proj=s.projected_scores(),
            player=s.player,
            disc=s.discarded[nd:],
            draw=None if s.over else s.current,
        )
        game["steps"].append(step)
    return game


def write_jsonl_gz(path: Path, games: list[dict]) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        for g in games:
            f.write((json.dumps(g, separators=(",", ":")) + "\n").encode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", default=str(ROOT.parent / "carcassonne-research"))
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.research) / "src"))
    from carcassonne.tiles import load_tileset

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "variants_reference.json").write_text(json.dumps(variants_reference(load_tileset())) + "\n")
    full = [(seed, 0.3 if seed < 15 else 0.9, True) for seed in range(30)]
    hashed = [(seed, 0.3 if seed < 1500 else 0.9, False) for seed in range(1000, 2000)]
    with Pool(initializer=sys.path.insert, initargs=(0, str(Path(a.research) / "src"))) as pool:
        for name, args, chunk in (("traces_full.jsonl.gz", full, 1), ("traces_hash.jsonl.gz", hashed, 8)):
            games = pool.map(play, args, chunksize=chunk)
            write_jsonl_gz(OUT / name, games)
            steps = [st for g in games for st in g["steps"]]
            n_ex = [len(st["excluded"]) if "excluded" in st else st["n_excluded"] for st in steps]
            n_legal = sum(len(st["legal"]) if "legal" in st else st["n_legal"] for st in steps)
            print(f"{name}: 除いた手 {sum(n_ex)}（局面 {sum(x > 0 for x in n_ex)} / {len(steps)}、合法手 {n_legal}）")
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
