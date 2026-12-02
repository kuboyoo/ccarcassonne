"""WASM のビルドが Python の binding とビット一致することの検査（docs/WASM.md「テスト」）。

node で tests/wasm/driver.mjs を動かし、同じ手順を Python の binding で再生して比べる。
build/wasm（`emcmake cmake -S . -B build/wasm && cmake --build build/wasm`）か node が無ければ skip。
"""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import ccarcassonne as cc

ROOT = Path(__file__).resolve().parents[1]
WASM = Path(os.environ.get("CCARCASSONNE_WASM_DIR", ROOT / "build" / "wasm"))
RESEARCH = ROOT.parent / "carcassonne-research"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    NODE is None or not (WASM / "ccarcassonne_core.wasm").exists(), reason="node と build/wasm が要る"
)
MULTIPLE = 32


def node(cmd: str, **args):
    r = subprocess.run(
        [NODE, str(ROOT / "tests" / "wasm" / "driver.mjs"), str(WASM)],
        input=json.dumps({"cmd": cmd, **args}), capture_output=True, text=True, timeout=1200,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def sha(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def f32_bits(a) -> list:
    return np.asarray(a, dtype=np.float32).view(np.uint32).tolist()


# ---- 手順の記録 ------------------------------------------------------------------


def draw(g, rng) -> list:
    """乱数で引き（draw_random）、WASM へ渡す種類の列（捨てた種類、最後が引いた種類）を返す。"""
    before = np.array(g.remaining)
    t = g.draw_random(rng)
    diff = before - np.array(g.remaining)
    diff[t] -= 1
    return np.repeat(np.arange(cc.NUM_TYPES), diff).tolist() + [t]


def random_game(seed: int, stop=lambda g, ply: False):
    """乱択（偶数の seed は全合法手から一様、奇数は貪欲法 ε=0.3）の対局。stop が真の AWAIT_MOVE で止める。

    (局面, 手順) を返す。手順は [{d: 引きの種類の列, m: 手（-1 は置かずに止めた）}]。"""
    rng = cc.Rng(seed)
    g = cc.Game()
    turns = []
    while g.phase != cc.OVER:
        d = draw(g, rng)
        if stop(g, len(turns)):
            turns.append({"d": d, "m": -1})
            return g, turns
        if seed % 2 == 0:
            moves = g.legal_moves()
            m = int(moves[rng.below(len(moves))])
        else:
            m = int(cc.greedy_move(g, rng, 0.3, 1.0))
        g.apply(m)
        turns.append({"d": d, "m": m})
    return g, turns


def point(g, sym: int) -> dict:
    """driver.mjs の point と同じ記録。"""
    proj = g.projected_scores()
    tiles = g.tiles()
    out = {
        "info": [g.phase, g.player, g.cur_type, *g.scores, *g.supply, *proj, len(tiles), *g.remaining],
        "tiles": sha(tiles.astype(np.int32)),
        "meeples": sha(g.meeples().astype(np.int32)),
    }
    legal = g.legal_moves() if g.phase == cc.AWAIT_MOVE else np.zeros(0, np.uint32)
    out["n_legal"] = len(legal)
    out["legal"] = sha(legal.astype(np.uint32))
    if g.phase == cc.OVER:
        out["winner"] = g.winner()
    if g.phase != cc.OVER:
        n = int(cc.encode([g], np.array([sym]), 4096)["n_tokens"][0])
        t = -(-n // MULTIPLE) * MULTIPLE
        e = cc.encode([g], np.array([sym]), t)
        out["t"] = t
        out["obs"] = sha(e["tokens"].astype(np.float32), e["coords"].astype(np.int32), e["n_tokens"].astype(np.int32),
                         e["globals"].astype(np.float32), e["legal_ids"].astype(np.int32),
                         e["legal_offsets"].astype(np.int32))
    return out


def replay_points(turns) -> list:
    g = cc.Game()
    pts = []
    for turn in turns:
        for t in turn["d"]:
            if g.placeable_mask() >> t & 1:
                g.draw(t)
            else:
                g.discard(t)
        if g.phase == cc.AWAIT_MOVE:
            pts.append(point(g, len(pts) % 8))
        if turn["m"] >= 0:
            g.apply(turn["m"])
            pts.append(point(g, len(pts) % 8))
    return pts


# ---- 決まった評価器と網（driver.mjs と同じ式） -------------------------------------------


def fixed_eval(batch):
    n = np.diff(batch["legal_offsets"])
    priors = np.repeat((1.0 / np.maximum(n, 1)).astype(np.float32), n)
    g = batch["globals"].astype(np.float64)
    values = np.clip((g[:, 55] - g[:, 56]) / 32, -1, 1).astype(np.float32)
    return priors, values


def fixed_net(batch):
    tok = batch["tokens"][:, :, :56].astype(np.int64)
    B, T = tok.shape[:2]
    j = np.arange(56)[None, None, :]
    k = np.arange(T)[None, :, None]
    policy = ((((tok * 7 + j * 3 + k * 5) % 23) - 11) / 4).astype(np.float32)
    g = batch["globals"].astype(np.int64)
    value = ((g[:, 55] - g[:, 56]) / 8 + (batch["n_tokens"].astype(np.int64) % 5 - 2) / 4).astype(np.float32)
    return policy, value


def postprocess(policy, value, legal_ids, legal_offsets, dtype=np.float64):
    """学習側の legal_log_softmax と 2·sigmoid − 1 を numpy で（dtype で計算し float32 へ丸める。和は並びの順）。"""
    flat = policy.reshape(len(policy), -1).astype(dtype)
    priors = np.zeros(len(legal_ids), np.float32)
    for i in range(len(flat)):
        lo, hi = int(legal_offsets[i]), int(legal_offsets[i + 1])
        if lo == hi:
            continue
        s = flat[i, legal_ids[lo:hi]] - flat[i, legal_ids[lo:hi]].max()
        z = dtype(0)
        for e in np.exp(s):
            z = dtype(z + e)
        priors[lo:hi] = np.exp(s - np.log(z))
    one = dtype(1)
    values = dtype(2) * (one / (one + np.exp(-value.astype(dtype)))) - one
    return priors, values.astype(np.float32)


def net_eval(batch):
    policy, value = fixed_net(batch)
    return postprocess(policy, value, batch["legal_ids"], batch["legal_offsets"])


# ---- テスト ----------------------------------------------------------------------


def test_replay_matches_native():
    """乱択の300局の毎点で、合法手・状態・タイル・ミープル・観測が Python の binding とビット一致。"""
    games = [random_game(seed)[1] for seed in range(300)]
    out = node("replay", games=games)
    assert out["fingerprint"] == cc.OBSERVATION_FINGERPRINT
    assert out["version"] == cc.OBSERVATION_VERSION
    assert out["rules_version"] == cc.RULES_VERSION
    n_points = 0
    for seed, (turns, got) in enumerate(zip(games, out["games"])):
        want = replay_points(turns)
        assert len(got) == len(want)
        for i, (a, b) in enumerate(zip(got, want)):
            assert a == b, (seed, i)
        assert want[-1]["info"][0] == cc.OVER
        n_points += len(want)
    assert n_points > 300 * 130


def positions():
    """探索の根: 序盤・中盤・終盤の AWAIT_MOVE の局面（手順つき）。"""
    out = []
    for seed, ply in [(11, 3), (12, 30), (13, 55), (14, 45)]:
        g, turns = random_game(seed, lambda g, p, ply=ply: p == ply)
        assert g.phase == cc.AWAIT_MOVE
        out.append((g, turns))
    return out


CONFIGS = [
    (dict(slots=1, leaf_batch=8), 200, True),
    (dict(slots=1, leaf_batch=1, root_expand_all=True, sym_mode="none"), 200, False),
    (dict(slots=1, leaf_batch=8, sym_mode="leaf", fpu_reduction=-0.5, vl_penalty=0.5, pw_c=2.0, pw_alpha=0.3,
          dirichlet_total_alpha=5.0, dirichlet_epsilon=0.5, c_puct=1.5, token_multiple=16), 200, True),
    (dict(slots=2, leaf_batch=16, root_expand_all=True), 800, True),
    (dict(slots=1, leaf_batch=32), 800, False),
]
JS_NAMES = dict(slots="slots", leaf_batch="leafBatch", c_puct="cPuct", fpu_reduction="fpuReduction",
                vl_penalty="vlPenalty", pw_c="pwC", pw_alpha="pwAlpha", dirichlet_total_alpha="dirichletTotalAlpha",
                dirichlet_epsilon="dirichletEpsilon", sym_mode="symMode", token_multiple="tokenMultiple",
                root_expand_all="rootExpandAll")


def python_search(g, config, simulations, noise, seed, slots_used, evaluate):
    s = cc.SearchSession(cc.SearchConfig(threads=1, **config))
    for slot in slots_used:
        s.set_root(slot, g, simulations, noise, seed + slot)
    while not s.all_done():
        s.apply(*evaluate(s.collect()))
    out = []
    for slot in slots_used:
        visits, q = s.root_visits(slot), s.root_q(slot)
        most = visits == visits.max()
        best = int(np.flatnonzero(most & (q == q[most].max()))[0])
        out.append(dict(moves=s.root_moves(slot).tolist(), visits=visits.tolist(), q=f32_bits(q),
                        priors=f32_bits(s.root_priors(slot)), value=f32_bits([s.root_value(slot)])[0],
                        raw=f32_bits([s.root_raw_value(slot)])[0], sims=s.simulations(slot),
                        best=int(s.root_moves(slot)[best])))
    return out


@pytest.mark.parametrize("evaluator", ["fixed", "logits"])
def test_search_matches_native(evaluator):
    """同じ局面・設定・seed の探索の根の統計が Python の SearchSession とビット一致（logits は WASM の中の後処理）。"""
    cases, want = [], []
    for g, turns in positions():
        for config, sims, noise in CONFIGS:
            slots_used = list(range(config["slots"]))
            cases.append(dict(turns=turns, config={JS_NAMES[k]: v for k, v in config.items()}, simulations=sims,
                              noise=noise, seed=7, evaluator=evaluator, slots_used=slots_used))
            want.append(python_search(g, config, sims, noise, 7, slots_used,
                                      fixed_eval if evaluator == "fixed" else net_eval))
    got = node("search", cases=cases)
    for i, (a, b) in enumerate(zip(got, want)):
        assert a["slots"] == b, i


def test_postprocess_matches_numpy():
    """単一局面の符号化＋後処理の priors・価値が、学習側と同じ式の numpy（float64 で計算して float32 へ丸める）とビット一致。
    float32 で計算した場合（学習側の torch と同じ精度）との差は数 ulp に収まる。"""
    cases, want, want32 = [], [], []
    for seed in range(40):
        g, turns = random_game(seed, lambda g, p, ply=10 + seed: p == ply)
        sym = seed % 8
        n = int(cc.encode([g], np.array([sym]), 4096)["n_tokens"][0])
        e = cc.encode([g], np.array([sym]), -(-n // MULTIPLE) * MULTIPLE)
        policy, value = fixed_net(e)
        cases.append(dict(turns=turns, sym=sym))
        for out, dtype in [(want, np.float64), (want32, np.float32)]:
            priors, values = postprocess(policy, value, e["legal_ids"], e["legal_offsets"], dtype)
            out.append(f32_bits(priors) + f32_bits(values))
    got = [x["priors"] + [x["value"]] for x in node("postprocess", cases=cases)]
    assert sum(map(len, got)) > 1000
    assert got == want
    ulp = [abs(a - b) for x, y in zip(got, want32) for a, b in zip(x, y)]
    assert max(ulp) <= 32, max(ulp)


def test_progress_and_memory():
    """collect/apply を1回ずつ回すと、毎回の根の統計で済んだ探索数が増え、訪問数の合計と一致する。3200探索・葉の束32。"""
    g, turns = random_game(21, lambda g, p: p == 20)
    out = node("progress", turns=turns, config=dict(leafBatch=32, rootExpandAll=True), simulations=3200, seed=3)
    sims = out["sims"]
    assert all(a == b for a, b in sims)
    assert all(x[0] <= y[0] for x, y in zip(sims, sims[1:]))
    assert sims[-1][0] == 3200
    assert len(sims) > 3200 // 32
    assert out["heapBytes"] < 256 << 20


def test_solve_matches_native():
    """終盤（山札 0〜3枚）の読み切りが Python の solve(threads=1) と一致。"""
    cases, want = [], []
    for seed in range(24):
        r = seed % 4
        g, turns = random_game(100 + seed, lambda g, p, r=r: sum(g.remaining) <= r)
        if g.phase != cc.AWAIT_MOVE:
            continue
        exact, score_diff = seed % 3 != 2, seed % 2 == 0
        res = cc.solve(g, 0, 1, exact=exact, score_diff=score_diff)
        cases.append(dict(turns=turns, maxNodes=0, exact=exact, scoreDiff=score_diff))
        want.append(res)
    assert len(cases) >= 16
    got = node("solve", cases=cases)
    for a, b in zip(got, want):
        assert a["status"] == b["status"]
        assert a["best"] == (-1 if b["best_move"] is None else b["best_move"])
        for k, kk in [("win", "win_prob"), ("diff", "expected_score_diff")]:
            assert (a[k] is None and np.isnan(b[kk])) or a[k] == b[kk]


@pytest.mark.skipif(not (RESEARCH / "web" / "carcassonne_engine.js").exists(), reason="carcassonne-research が要る")
def test_research_js_engine():
    """先方の JS エンジンと乱択の300局を同じ引き・同じ手で進め、毎手の合法手の集合・得点・手持ち・予測得点、終局が一致。"""
    out = node("research", researchDir=str(RESEARCH), seeds=list(range(300)), meepleProbs=[0.3, 0.6, 0.9])
    assert out["mismatches"] == []
    assert out["games"] == 300 and out["moves"] > 300 * 60 and out["meeplesPlaced"] > 1000 and out["discards"] > 0
    for ours, theirs in out["finals"]:
        assert ours == theirs
    # 種類・向き（描画の PLAY_DATA.tiles の番号）は data/tiles.json と恒等
    tiles = json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]
    num_rot = cc.tile_table()["num_rot"]
    assert out["tiles"] == [[t["id"], t["count"], int(num_rot[i])] for i, t in enumerate(tiles)]
