"""UCP の表記の基準データ tests/data/ucp/ を作る（docs/PROTOCOL.md §6）。手で編集しない。

- game_*.kifu: 貪欲法（meeple_cost 2.5）の固定の seed の局。最初の2局と、捨てのある最初の局。
- positions.txt: 乱択の1局の毎局面の CPN と、手持ちがあればタブに続けて全合法手の正準形（legal_moves の順）。

    python tools/gen_ucp_reference.py
"""

from __future__ import annotations

from pathlib import Path

import ccarcassonne as cc

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "ucp"


def _kifus() -> list:
    kifus = cc.kifus_from_bundle(cc.play_greedy_games(200, 2026, 0.0, 2.5, threads=1))
    chosen = kifus[:2] + [next(k for k in kifus if any(m.discards for m in k.moves))]
    for k in chosen:
        k.headers = {"Player0": "greedy (meeple_cost 2.5)", "Player1": "greedy (meeple_cost 2.5)", "Rules": "base72"}
    return chosen


def _positions() -> str:
    rng = cc.Rng(7)
    g = cc.Game()
    lines = [cc.to_cpn(g)]
    while g.phase != cc.OVER:
        g.draw_random(rng)
        ms = g.legal_moves().tolist()
        lines.append(cc.to_cpn(g) + "\t" + " ".join(cc.format_move(m, g.cur_type) for m in ms))
        g.apply(ms[rng.below(len(ms))])
        lines.append(cc.to_cpn(g))
    return "\n".join(lines) + "\n"


def render() -> dict[str, str]:
    files = {f"game_{i}.kifu": cc.build_kifu_text(k) for i, k in enumerate(_kifus())}
    files["positions.txt"] = _positions()
    return files


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in render().items():
        (OUT / name).write_text(text)
        print(f"wrote {OUT / name}")
