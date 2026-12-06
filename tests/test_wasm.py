"""WASM のビルドが Python の binding とビット一致することの検査（docs/WASM.md「テスト」）。

node で tests/wasm/driver.mjs を動かし、同じ手順を Python の binding で再生して比べる。
build/wasm（`emcmake cmake -S . -B build/wasm && cmake --build build/wasm`）か node が無ければ skip。
"""

import hashlib
import json
import math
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


def endgames(r: int, n: int, seed: int, keep=lambda g: True) -> list:
    """乱択・貪欲法の対局で山札が r 枚以下になった AWAIT_MOVE の局面（keep が真のもの）を n 個。"""
    out = []
    while len(out) < n:
        g, _ = random_game(seed, lambda g, p: sum(g.remaining) <= r)
        seed += 1
        if g.phase == cc.AWAIT_MOVE and sum(g.remaining) == r and keep(g):
            out.append(g)
    return out


def same(a, b) -> bool:
    """WASM の結果（JSON。NaN は None）と Python の solve の結果。"""
    best = -1 if b["best_move"] is None else b["best_move"]
    return (a["status"] == b["status"] and a["best"] == best
            and all((a[k] is None and np.isnan(b[kk])) or a[k] == b[kk]
                    for k, kk in [("win", "win_prob"), ("diff", "expected_score_diff")]))


def test_solve_matches_native():
    """終盤（山札 0〜3枚）の読み切りが Python の solve(threads=1) と一致（根の手を限る moves も）。"""
    cases, want = [], []
    for seed in range(24):
        r = seed % 4
        g, _ = random_game(100 + seed, lambda g, p, r=r: sum(g.remaining) <= r)
        if g.phase != cc.AWAIT_MOVE:
            continue
        exact, score_diff = seed % 3 != 2, seed % 2 == 0
        snap = g.snapshot().hex()
        cases.append(dict(snap=snap, exact=exact, scoreDiff=score_diff))
        want.append(cc.solve(g, 0, 1, exact=exact, score_diff=score_diff))
        legal = g.legal_moves().tolist()
        for moves in ([legal[-1]], legal[::3]):
            cases.append(dict(snap=snap, moves=moves, scoreDiff=score_diff))
            want.append(cc.solve(g, 0, 1, score_diff=score_diff, moves=moves))
    assert len(cases) >= 48
    got = node("solve", cases=cases)
    for a, b in zip(got, want):
        assert same(a, b)


def test_solve_rejects_bad_moves():
    g = endgames(1, 1, 300)[0]
    snap = g.snapshot().hex()
    m = int(g.legal_moves()[0])
    r = subprocess.run([NODE, "--input-type=module", "-e", f"""
        const {{ loadCcarcassonne }} = await import({json.dumps((WASM / "ccarcassonne.mjs").as_uri())});
        const cc = await loadCcarcassonne();
        const g = cc.Game.fromSnapshot(Buffer.from("{snap}", "hex"));
        for (const moves of [[{m}, {m}], [12345]]) {{
          try {{ cc.solve(g, {{ moves }}); console.log("ok"); }} catch (e) {{ console.log("error"); }}
        }}"""], capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["error", "error"], r.stderr


def test_solve_score_diff_interrupted_by_nodes():
    """期待得点差の段（手順 4）の途中で節点数の上限に届くと、勝つ確率だけの読み切りと同じ状態・手・勝つ確率で、期待得点差は NaN。"""
    cases, want = [], []
    for g in endgames(3, 40, 400, keep=lambda g: len(g.legal_moves()) >= 20):
        win = cc.solve(g, 0, 1, score_diff=False)
        full = cc.solve(g, 0, 1)
        if full["nodes"] < win["nodes"] + 10000:
            continue
        cases.append(dict(snap=g.snapshot().hex(), maxNodes=win["nodes"] + 1, scoreDiff=True))
        want.append({**win, "expected_score_diff": math.nan})
    assert len(cases) >= 5 and {w["status"] for w in want} >= {cc.SOLVED}
    got = node("solve", cases=cases)
    for a, b in zip(got, want):
        assert same(a, b)


def test_solve_deadline():
    """時間の期限: maxMs = 1 の重い局面は TIMEOUT がすぐ返る。勝つ確率の段だけ済む長さなら手と勝つ確率が返り、期待得点差は NaN。"""
    heavy = endgames(5, 2, 500, keep=lambda g: len(g.legal_moves()) >= 40)
    got = node("solve", cases=[dict(snap=g.snapshot().hex(), maxMs=1) for g in heavy])
    for a in got:
        assert a["status"] == cc.TIMEOUT and a["best"] == -1 and a["win"] is None and a["diff"] is None
        assert a["ms"] < 200
    # 勝つ確率の段が軽く、期待得点差の段が重い局面
    for g in endgames(3, 60, 600, keep=lambda g: len(g.legal_moves()) >= 20):
        win = cc.solve(g, 0, 1, score_diff=False)
        full = cc.solve(g, 0, 1)
        if full["elapsed_ms"] < 20 * win["elapsed_ms"] + 200:
            continue
        snap = g.snapshot().hex()
        w = node("solve", cases=[dict(snap=snap, scoreDiff=False)])[0]
        # 負荷で揺れるので、期限を伸ばしながら勝つ確率の段が済むまで試す（期待得点差の段は済まない長さに限る）
        for k in (3, 6, 12):
            limit = max(5, math.ceil(k * w["ms"]) + 5)
            if limit > full["elapsed_ms"] / 4:
                break
            a = node("solve", cases=[dict(snap=snap, maxMs=limit, scoreDiff=True)])[0]
            if a["status"] != cc.TIMEOUT:
                assert same(a, {**win, "expected_score_diff": math.nan})
                assert a["ms"] < limit + 100
                return
    pytest.fail("場面が見つからない")


def test_snapshot_roundtrip():
    """Python の snapshot を WASM で復元した局面が Python と一致し、WASM から取り出したバイト列が元と同じ。"""
    games, want = [], []
    for seed in range(40):
        for stop in (5, 30, 60):
            g, _ = random_game(700 + seed, lambda g, p, stop=stop: p == stop)
            games.append(g)
        games.append(random_game(700 + seed)[0])  # 終局
        g = games[-2].copy()
        if g.phase == cc.AWAIT_MOVE:
            g.apply(int(g.legal_moves()[0]))  # AWAIT_DRAW
            games.append(g)
    snaps = [g.snapshot().hex() for g in games]
    want = [point(g, i % 8) for i, g in enumerate(games)]
    assert {w["info"][0] for w in want} == {cc.AWAIT_DRAW, cc.AWAIT_MOVE, cc.OVER}
    out = node("snapshot", snaps=snaps, bad=[snaps[0][:-2], snaps[0] + "00", ""])
    assert out["size"] * 2 == len(snaps[0])
    for i, (a, b) in enumerate(zip(out["out"], want)):
        assert a["point"] == b, i
        assert a["back"] == snaps[i]
    assert all(e is not None for e in out["errors"])
    # 往復: WASM から取り出したバイト列を Python で戻すと同じ局面
    for i, g in enumerate(games[:20]):
        assert point(cc.Game.from_snapshot(bytes.fromhex(out["out"][i]["back"])), i % 8) == want[i]


def test_apply_trusted():
    """docs/RULES.md「占有の判定」の例の手: apply は拒み、applyTrusted は Python の apply_trusted と同じ局面にする。"""
    from ccarcassonne import ucp

    g = ucp.from_cpn("D0,0@0;J0,1@2;E0,-1@1+CE1;A-1,0@1+M0;S1,-1@1+FNNW1 / 0,0 / 0 / J / -")
    m = cc.pack_move(1, 0, 1, 5)
    out = node("trusted", snap=g.snapshot().hex(), move=m)
    g.apply_trusted(m)
    assert out["rejected"]
    assert out["point"] == point(g, 0)


@pytest.mark.skipif(not (RESEARCH / "web" / "carcassonne_engine.js").exists(), reason="carcassonne-research が要る")
def test_research_js_engine():
    """先方の JS エンジンと乱択の300局を同じ引き・同じ手で進め、毎手の得点・手持ち・予測得点、終局が一致。

    合法手の集合の差は「先方だけが合法」で、先方でタイルだけ置いた後にその断片の地物にミープルがいる手（docs/RULES.md
    「占有の判定」）に限る。先方の乱択がその手を選んだら applyTrusted で適用する（docs/WASM.md「先方の履歴の再生」）。"""
    out = node("research", researchDir=str(RESEARCH), seeds=list(range(300)), meepleProbs=[0.3, 0.6, 0.9])
    assert out["mismatches"] == []
    assert out["games"] == 300 and out["moves"] > 300 * 60 and out["meeplesPlaced"] > 1000 and out["discards"] > 0
    print("先方だけ合法の手", out["onlyTheirs"], "局面", out["diffPositions"], "/", out["moves"], "applyTrusted", out["trusted"])
    assert out["onlyTheirs"] > 0 and out["diffPositions"] > 0
    for ours, theirs in out["finals"]:
        assert ours == theirs
    # 種類・向き（描画の PLAY_DATA.tiles の番号）は data/tiles.json と恒等
    tiles = json.loads((ROOT / "data" / "tiles.json").read_text())["tiles"]
    num_rot = cc.tile_table()["num_rot"]
    assert out["tiles"] == [[t["id"], t["count"], int(num_rot[i])] for i, t in enumerate(tiles)]
