"""参照実装（carcassonne-research）の棋譜との全手一致（DESIGN §6-3）。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import load_traces

import ccarcassonne as cc

TILES = json.loads((Path(__file__).resolve().parents[1] / "data" / "tiles.json").read_text())
START_COUNTS = [t["count"] for t in TILES["tiles"]]


def _draw(g: cc.Game, counts: list[int], disc: list[int], draw: int) -> None:
    for t in disc:
        g.discard(t)
        counts[t] -= 1
    g.draw(draw)
    counts[draw] -= 1
    assert g.phase == cc.AWAIT_MOVE and g.cur_type == draw


def replay(game: dict) -> None:
    g = cc.Game()
    counts = list(START_COUNTS)
    counts[cc.START_TYPE] -= 1
    _draw(g, counts, game["disc"], game["draw"])
    for i, step in enumerate(game["steps"]):
        where = (game["seed"], i)
        legal = np.sort(g.legal_moves())
        if "legal" in step:
            assert legal.tolist() == step["legal"], where
        else:
            assert len(legal) == step["n_legal"], where
            digest = hashlib.blake2b(legal.astype("<u4").tobytes(), digest_size=8).hexdigest()
            assert digest == step["legal_hash"], where
        assert g.is_legal(step["move"]), where
        g.apply(step["move"])
        if step["draw"] is None:
            assert g.phase == cc.OVER, where
            assert sorted(t for t, c in enumerate(counts) for _ in range(c)) == sorted(step["disc"]), where
            counts = [0] * len(counts)
        else:
            assert g.phase == cc.AWAIT_DRAW, where
            assert list(g.remaining) == counts, where
            _draw(g, counts, step["disc"], step["draw"])
        assert list(g.remaining) == counts, where
        assert list(g.scores) == step["scores"], where
        assert list(g.supply) == step["supply"], where
        assert list(g.projected_scores()) == step["proj"], where
        assert g.player == step["player"], where
    assert g.phase == cc.OVER
    assert len(g.legal_moves()) == 0


@pytest.mark.parametrize("name", ["traces_full.jsonl.gz", "traces_hash.jsonl.gz"])
def test_reference_traces(name):
    games = load_traces(name)
    assert len(games) == (30 if "full" in name else 1000)
    assert {g["meeple_prob"] for g in games} == {0.3, 0.9}
    for game in games:
        replay(game)
