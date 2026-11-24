"""棋譜の束（docs/OBSERVATION.md「API」）を作る・再生するテスト用の道具。"""

from __future__ import annotations

import numpy as np
from conftest import load_traces

import ccarcassonne as cc


class Recorder:
    """1局を打ちながら、引き・捨て・手を記録する。"""

    def __init__(self, sym: int = 0):
        self.g = cc.Game(sym)
        self.draws: list[int] = []
        self.discards: list[list[int]] = []
        self.moves: list[int] = []

    def draw(self, t: int) -> None:
        self.g.draw(t)
        self.draws.append(t)
        self.discards.append([])

    def draw_random(self, rng: cc.Rng) -> int:
        before = list(self.g.remaining)
        t = self.g.draw_random(rng)
        gone = [b - a for b, a in zip(before, self.g.remaining)]
        gone[t] -= 1
        self.draws.append(t)
        self.discards.append([k for k, c in enumerate(gone) for _ in range(c)])
        return t

    def apply(self, m: int) -> None:
        self.g.apply(m)
        self.moves.append(m)

    def game(self) -> dict:
        assert self.g.phase == cc.OVER
        return {"draws": self.draws, "discards": self.discards, "moves": self.moves, "final_scores": list(self.g.scores)}


def bundle(games: list[dict]) -> dict:
    """1局ずつの dict（draws, discards=手ごとのリスト, moves, final_scores）を束にする。"""
    draws = [t for g in games for t in g["draws"]]
    per_move = [d for g in games for d in g["discards"]]
    return {
        "draws": np.array(draws, np.uint8),
        "discards": np.array([t for d in per_move for t in d], np.uint8),
        "discard_offsets": np.cumsum([0] + [len(d) for d in per_move]).astype(np.int32),
        "moves": np.array([m for g in games for m in g["moves"]], np.uint32),
        "game_offsets": np.cumsum([0] + [len(g["moves"]) for g in games]).astype(np.int32),
        "final_scores": np.array([g["final_scores"] for g in games], np.int16).reshape(-1, 2),
    }


def unbundle(b: dict) -> list[dict]:
    out = []
    go, do = b["game_offsets"].tolist(), b["discard_offsets"].tolist()
    for i in range(len(go) - 1):
        lo, hi = go[i], go[i + 1]
        out.append({
            "draws": b["draws"][lo:hi].tolist(),
            "discards": [b["discards"][do[k]:do[k + 1]].tolist() for k in range(lo, hi)],
            "moves": b["moves"][lo:hi].tolist(),
            "final_scores": b["final_scores"][i].tolist(),
        })
    return out


def trace_games(name: str = "traces_full.jsonl.gz") -> list[dict]:
    """参照実装の基準の棋譜を1局ずつの dict にする。"""
    out = []
    for t in load_traces(name):
        steps = t["steps"]
        out.append({
            "draws": [t["draw"]] + [s["draw"] for s in steps[:-1]],
            "discards": [t["disc"]] + [s["disc"] for s in steps[:-1]],
            "moves": [s["move"] for s in steps],
            "final_scores": steps[-1]["scores"],
        })
    return out


def replay(game: dict, sym: int = 0):
    """各手について (着手前の局面, 着手後の局面) を返す。sym なら全部を変換して再生する。"""
    g = cc.Game(sym)
    out = []
    for t, disc, m in zip(game["draws"], game["discards"], game["moves"]):
        for d in disc:
            g.discard(cc.transform_type(d, sym))
        g.draw(cc.transform_type(t, sym))
        before = g.copy()
        g.apply(cc.transform_move(m, t, sym))
        out.append((before, g.copy()))
    assert g.phase == cc.OVER
    return out


def placements(game: dict) -> list:
    """対局の全手のうちミープルを置いたもの（player, x, y, slot）。"""
    out = []
    for i, m in enumerate(game["moves"]):
        x, y, _, slot = cc.unpack_move(m)
        if slot:
            out.append((i % 2, x, y, slot))
    return out
