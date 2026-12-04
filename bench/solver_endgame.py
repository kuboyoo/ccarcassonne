"""終盤の読み切りの計測（docs/SOLVER.md「採用の前に測ること」、docs/BENCHMARK.md「終盤の読み切り」）。

    python bench/solver_endgame.py dist  [--games 300] [--r 0,1,2,3,4,5] [--cap-ms 10000] [--batch-threads 8]
    python bench/solver_endgame.py diff  [--games 300] [--r 1,2,3]
    python bench/solver_endgame.py match --R 2 --pairs 1000 [--max-ms 3000] [--batch-threads 8]
    python bench/solver_endgame.py positions --r 3 --n 2000 --out r3.txt     # 局面の snapshot の hex（bench/wasm_solve.mjs の入力）
    python bench/solver_endgame.py wasm-check --positions r3.txt --json r3.json   # bench/wasm_solve.mjs の結果を native と照合

局面は公式の貪欲法（meeple_cost 2.5、epsilon 0.05）どうしの対局から、山札の残りが r 枚になった AWAIT_MOVE の局面を
1局につき r ごとに1つ取る（捨てで r を飛ばした局は、その r の局面がない）。
"""

import argparse
import math
import os
import time

import numpy as np

import ccarcassonne as cc

COST, EPS = 2.5, 0.05
NAMES = {cc.PROVEN_WIN: "WIN", cc.PROVEN_LOSS: "LOSS", cc.SOLVED: "SOLVED", cc.TIMEOUT: "TIMEOUT", cc.UNPROVEN: "UNPROVEN"}


def uptime():
    with open("/proc/loadavg") as f:
        return "load average " + " ".join(f.read().split()[:3])


def endgame_positions(games, rs, seed):
    """{r: [局面]}。"""
    rng = cc.Rng(seed)
    out = {r: [] for r in rs}
    for _ in range(games):
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            r = sum(g.remaining)
            if r in out:
                out[r].append(g.copy())
            g.apply(cc.greedy_move(g, rng, EPS, COST))
    return out


def pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=np.float64), q))


def summary(label, xs):
    return f"{label} 中央値 {pct(xs, 50):.4g} / 90% {pct(xs, 90):.4g} / 最悪 {max(xs):.4g}"


def measure(positions, mode, threads, cap_ms, batch_threads):
    """mode: proof / win / full。threads=1 は solve_batch（局面ごとに1スレッド）、それ以外は solve を1局面ずつ。"""
    kw = dict(exact=mode != "proof", score_diff=mode == "full")
    if threads == 1:
        b = cc.solve_batch(positions, cap_ms, batch_threads, **kw)
        rows = [dict(status=int(s), nodes=int(n), ms=float(t), diff=float(d))
                for s, n, t, d in zip(b["status"], b["nodes"], b["elapsed_ms"], b["expected_score_diff"])]
    else:
        rows = []
        for g in positions:
            res = cc.solve(g, cap_ms, threads, **kw)
            rows.append(dict(status=res["status"], nodes=res["nodes"], ms=res["elapsed_ms"], diff=res["expected_score_diff"]))
    for x in rows:  # 解けた: full は期待得点差まで済んだ、それ以外は TIMEOUT でない
        x["done"] = not math.isnan(x["diff"]) if mode == "full" else x["status"] != cc.TIMEOUT
    return rows


def cmd_dist(a):
    rs = [int(x) for x in a.r.split(",")]
    pos = endgame_positions(a.games, rs, a.seed)
    print(f"# dist games={a.games} seed={a.seed} cap_ms={a.cap_ms} cpus={os.cpu_count()} {uptime()}")
    for r in rs:
        ps = pos[r][: a.limit] if a.limit else pos[r]
        moves = [len(g.legal_moves()) for g in ps]
        print(f"\n## r={r} 局面 {len(ps)}  {summary('合法手', moves)}", flush=True)
        for mode in a.modes.split(","):
            for threads in (1, 0):
                t0 = time.time()
                res = measure(ps, mode, threads, a.cap_ms, a.batch_threads)
                kinds = {}
                for x in res:
                    kinds[NAMES[x["status"]]] = kinds.get(NAMES[x["status"]], 0) + 1
                ms = [x["ms"] for x in res]
                within = {lim: sum(x["done"] and x["ms"] <= lim for x in res) / len(res) for lim in (100, 1000, 3000)}
                print(f"{mode:5s} threads={'all' if threads == 0 else 1:3}  {summary('節点', [x['nodes'] for x in res])}  "
                      f"{summary('ms', ms)}  ≤0.1s {within[100]:.0%} ≤1s {within[1000]:.0%} ≤3s {within[3000]:.0%}  "
                      f"{kinds} 未完了 {sum(not x['done'] for x in res)}  (wall {time.time() - t0:.0f}s, {uptime()})", flush=True)


def cmd_diff(a):
    """読み切りの手（勝つ確率の最善）と、公式の貪欲法の手・1手読みの手の食い違いと勝つ確率の差。"""
    rs = [int(x) for x in a.r.split(",")]
    pos = endgame_positions(a.games, rs, a.seed)
    rng = cc.Rng(a.seed + 1)
    print(f"# diff games={a.games} seed={a.seed} cap_ms={a.cap_ms} {uptime()}")
    for r in rs:
        rows = []
        for g in pos[r]:
            best = cc.solve(g, a.cap_ms, 0, score_diff=False)
            if best["status"] == cc.TIMEOUT:
                rows.append(None)
                continue
            row = []
            for name, cost in (("greedy", COST), ("1ply", 0.0)):
                m = cc.greedy_move(g, rng, 0.0, cost)
                w = best["win_prob"] if m == best["best_move"] else cc.solve(g, a.cap_ms, 0, score_diff=False, moves=[m])["win_prob"]
                row.append(best["win_prob"] - w)
            rows.append(row)
        done = [x for x in rows if x is not None and not any(math.isnan(v) for v in x)]
        line = f"r={r} 局面 {len(rows)}（解けた {len(done)}）"
        for k, name in enumerate(("公式の貪欲法", "1手読み")):
            gaps = np.array([x[k] for x in done])
            worse = gaps > 0
            line += (f"  {name}: 勝つ確率が劣る手 {worse.mean():.1%}、差の平均 {gaps.mean():.4f}"
                     f"（劣る局面だけの平均 {gaps[worse].mean() if worse.any() else 0:.4f}）")
        print(line, flush=True)


def cmd_match(a):
    """公式の貪欲法と「r ≤ R で読み切りに切り替える公式の貪欲法」。seed ごとに先後を入れ替えた2局（引きの乱数は手の乱数と別）。"""
    pairs, R = a.pairs, a.R
    n = 2 * pairs
    games = [cc.Game() for _ in range(n)]
    draw_rng = [cc.Rng(1_000_003 * (i // 2) + 17) for i in range(n)]
    move_rng = [cc.Rng(1_000_003 * (i // 2) + 29) for i in range(n)]
    solver_seat = [i % 2 for i in range(n)]
    stats = dict(solved=0, timeout=0, changed=0)
    t0 = time.time()
    print(f"# match R={R} pairs={pairs} max_ms={a.max_ms} batch_threads={a.batch_threads} {uptime()}", flush=True)
    while True:
        need = []
        for i, g in enumerate(games):
            while g.phase != cc.OVER:
                if g.phase == cc.AWAIT_DRAW:
                    g.draw_random(draw_rng[i])
                if g.player == solver_seat[i] and sum(g.remaining) <= R:
                    need.append(i)
                    break
                g.apply(cc.greedy_move(g, move_rng[i], EPS, COST))
        if not need:
            break
        b = cc.solve_batch([games[i] for i in need], a.max_ms, a.batch_threads)
        for k, i in enumerate(need):
            g = games[i]
            fallback = cc.greedy_move(g, move_rng[i], EPS, COST)
            if int(b["status"][k]) == cc.TIMEOUT:
                stats["timeout"] += 1
                g.apply(fallback)
            else:
                stats["solved"] += 1
                m = int(b["best_move"][k])
                stats["changed"] += m != fallback
                g.apply(m)
    pts = np.array([float(g.winner() == s) for g, s in zip(games, solver_seat)])  # 同点は後手の勝ち（docs/RULES.md「勝敗」）
    pair = pts.reshape(pairs, 2).mean(axis=1)
    se = pair.std(ddof=1) / math.sqrt(pairs)
    differ = sum(games[2 * p].scores != games[2 * p + 1].scores for p in range(pairs))
    print(f"R={R}: 読み切り側の勝率 {pts.mean():.4f} ± {se:.4f}（seed の組ごとの標準誤差、{n}局）  "
          f"読み切りで指した手 {stats['solved']}（その局面で貪欲法が選んだ手と違う {stats['changed']}）、TIMEOUT {stats['timeout']}、"
          f"先後で結果の違う組 {differ}/{pairs}  wall {time.time() - t0:.0f}s  {uptime()}", flush=True)


def cmd_positions(a):
    """r 枚の局面を n 個（1局につき1つ。足りるまで対局を足す）、1行1局面の snapshot の hex で書く。"""
    rng = cc.Rng(a.seed)
    out = []
    while len(out) < a.n:
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            if sum(g.remaining) == a.r and len(out) < a.n:
                out.append(g.snapshot().hex())
            g.apply(cc.greedy_move(g, rng, EPS, COST))
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")


def cmd_wasm_check(a):
    """bench/wasm_solve.mjs の結果（--json）を native の solve（threads=1）と照合する（docs/WASM.md「読み切りの時間」）。

    (a) 勝つ確率まで（上限で TIMEOUT でない局面）: status・best_move・win_prob が一致。(b) 期待得点差まで済んだ局面: 4つとも一致。
    期待得点差の段が時間切れの局面: native の勝つ確率だけの読み切りと同じ status・best_move・win_prob で、その手の native の
    真の勝つ確率（moves=[その手]）が最善と同じ。(c) 手1つ: status・win_prob が一致。"""
    import json

    with open(a.positions) as f:
        games = [cc.Game.from_snapshot(bytes.fromhex(x.strip())) for x in f if x.strip()]
    rows = json.load(open(a.json))["rows"]
    assert len(rows) == len(games)
    nan = lambda x: math.nan if x is None else x  # noqa: E731
    eq = lambda x, y: (math.isnan(x) and math.isnan(y)) or x == y  # noqa: E731

    def same(w, n):
        return (w["status"] == int(n["status"]) and w["best"] == int(n["best_move"]) and eq(nan(w["win"]), float(n["win_prob"]))
                and eq(nan(w.get("diff")), float(n["expected_score_diff"])))

    bad = []
    win = cc.solve_batch(games, 0, a.batch_threads, score_diff=False)
    at = lambda b, i: {k: v[i] for k, v in b.items()}  # noqa: E731
    for i, x in enumerate(rows):
        if x["a"]["status"] != cc.TIMEOUT and not same({**x["a"], "diff": None}, at(win, i)):
            bad.append(("a", i))
    full_idx = [i for i, x in enumerate(rows) if x["b"]["diff"] is not None]
    full = cc.solve_batch([games[i] for i in full_idx], 0, a.batch_threads)
    for k, i in enumerate(full_idx):
        if not same(rows[i]["b"], at(full, k)):
            bad.append(("b", i))
    cut = [i for i, x in enumerate(rows) if x["b"]["diff"] is None and x["b"]["status"] != cc.TIMEOUT]
    for i in cut:
        b = rows[i]["b"]
        true = cc.solve(games[i], 0, 1, score_diff=False, moves=[b["best"]])["win_prob"]
        if not same({**b, "diff": None}, at(win, i)) or true != float(win["win_prob"][i]):
            bad.append(("b-cut", i))
    ncheck = 0
    for i, x in enumerate(rows):
        c = x["c"]
        if c is None or c["status"] == cc.TIMEOUT:
            continue
        n = cc.solve(games[i], 0, 1, score_diff=False, moves=[c["move"]])
        ncheck += 1
        if c["status"] != n["status"] or c["best"] != n["best_move"] or c["win"] != n["win_prob"]:
            bad.append(("c", i))
    na = sum(x["a"]["status"] != cc.TIMEOUT for x in rows)
    print(f"{a.json}: 局面 {len(rows)}  (a) {na}・(b) 期待得点差まで {len(full_idx)}・(b) 期待得点差の段が時間切れ {len(cut)}・"
          f"(c) {ncheck} を native と照合、食い違い {len(bad)} {bad[:10]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dist")
    d.add_argument("--games", type=int, default=300)
    d.add_argument("--r", default="0,1,2,3,4,5")
    d.add_argument("--modes", default="proof,win,full")
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--cap-ms", type=int, default=10000)
    d.add_argument("--batch-threads", type=int, default=8)
    d.add_argument("--seed", type=int, default=1)
    f = sub.add_parser("diff")
    f.add_argument("--games", type=int, default=300)
    f.add_argument("--r", default="1,2,3")
    f.add_argument("--cap-ms", type=int, default=10000)
    f.add_argument("--seed", type=int, default=2)
    m = sub.add_parser("match")
    m.add_argument("--R", type=int, required=True)
    m.add_argument("--pairs", type=int, default=1000)
    m.add_argument("--max-ms", type=int, default=3000)
    m.add_argument("--batch-threads", type=int, default=8)
    q = sub.add_parser("positions")
    q.add_argument("--r", type=int, required=True)
    q.add_argument("--n", type=int, default=2000)
    q.add_argument("--out", required=True)
    q.add_argument("--seed", type=int, default=3)
    c = sub.add_parser("wasm-check")
    c.add_argument("--positions", required=True)
    c.add_argument("--json", required=True)
    c.add_argument("--batch-threads", type=int, default=8)
    a = p.parse_args()
    {"dist": cmd_dist, "diff": cmd_diff, "match": cmd_match, "positions": cmd_positions,
     "wasm-check": cmd_wasm_check}[a.cmd](a)


if __name__ == "__main__":
    main()
