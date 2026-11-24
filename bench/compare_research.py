"""carcassonne-research との速さの比較（docs/BENCHMARK.md）。先方のリポジトリは読むだけ。

    NUMBA_CACHE_DIR=<作業用> PYTHONDONTWRITEBYTECODE=1 taskset -c 4 \\
        python bench/compare_research.py engine --research ../carcassonne-research
    python bench/compare_research.py search --threads 1 --workers 1     # 1コア（taskset で揃える）
    python bench/compare_research.py selfplay --games 8 --workers 4

numba・numpy と ccarcassonne が入った環境で動かす。Numba の初回コンパイルはウォームアップで済ませてから測る。
各項目は同じ実行の中で交互に --reps 回測り、中央値を出す（生の値も出す）。
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ccarcassonne as cc

R = None  # 先方のモジュール（load_research で読む）


def load_research(path: str) -> None:
    global R
    if not os.environ.get("NUMBA_CACHE_DIR"):
        raise SystemExit("NUMBA_CACHE_DIR を作業用の場所に向けて実行する（先方のリポジトリへ書かない）")
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(os.path.abspath(path), "src"))
    import carcassonne.agents as agents
    import carcassonne.fast as fast
    import carcassonne.fast_mcts as fast_mcts
    import carcassonne.selfplay as selfplay
    import carcassonne.state as state
    from numba import njit

    @njit
    def rollouts(S0, W, T, P, n, stamp, stamp_box, out_cell, out_g, free, rec):
        """Numba の中で n 局: 初期局面を複製し、山札の未公開部分を引き直して終局まで乱択（先方の rollout）。"""
        moves = 0
        for _ in range(n):
            fast_mcts.copy_into(W, S0)
            fast_mcts.shuffle_rest(W)
            fast.rollout(W, T, P, 0.3, -1, stamp, stamp_box, out_cell, out_g, free, rec)
            moves += W[10][fast.SC_N] - 1
        return moves

    @njit
    def copies(S, W, n):
        for _ in range(n):
            fast_mcts.copy_into(W, S)
        return W[10][0]

    @njit
    def games_with_gen(S0, W, T, P, n, gen, stamp, stamp_box, out_cell, out_g, free):
        """n 局を乱択（ミープル 0.3）で打つ。gen なら各局面で全合法手（配置 × 置かない＋置ける断片）を数える。"""
        positions = 0
        legal = 0
        sc = W[10]
        for _ in range(n):
            fast_mcts.copy_into(W, S0)
            fast_mcts.shuffle_rest(W)
            while sc[fast.SC_OVER] == 0:
                if gen:
                    stamp_box[0] += 1
                    k = fast.gen_placements(W, T, sc[fast.SC_CUR], stamp, stamp_box[0], out_cell, out_g, False)
                    for j in range(k):
                        legal += 1
                        if sc[fast.SC_SUP0 + sc[fast.SC_PL]] > 0:
                            for pi in range(T[1][out_g[j]]):
                                if fast.piece_free(W, T, P, out_cell[j], out_g[j], pi):
                                    legal += 1
                positions += 1
                cell, g, piece = fast.random_move(W, T, P, 0.3, stamp, stamp_box, out_cell, out_g, free)
                fast.apply_move(W, T, P, cell, g, piece, stamp, stamp_box, out_cell, out_g)
        return positions, legal

    R = argparse.Namespace(agents=agents, fast=fast, fast_mcts=fast_mcts, selfplay=selfplay, state=state,
                           rollouts=rollouts, copies=copies, games_with_gen=games_with_gen)


def median_table(rows: dict[str, list[float]], unit: str) -> None:
    for name, vals in rows.items():
        raw = ", ".join(f"{v:.6g}" for v in vals)
        print(f"  {name}: median {statistics.median(vals):.6g} {unit}  [{raw}]")


def timed(fn, min_seconds: float) -> tuple[float, int]:
    """fn() を min_seconds 以上くり返し、(経過秒, 回数) を返す。"""
    n = 0
    t0 = time.perf_counter()
    while True:
        fn()
        n += 1
        dt = time.perf_counter() - t0
        if dt >= min_seconds:
            return dt, n


# ---- 1. エンジン単体 ---------------------------------------------------------------------------


def engine(args) -> None:
    fast_obj = R.fast.Fast()
    sc = fast_obj.scratch
    T, P = fast_obj.T, fast_obj.P
    ts = fast_obj.ts
    base = [i for i, t in enumerate(ts.types) for _ in range(t.count)]
    base.remove(ts.start)
    rng = random.Random(1)
    R.fast.seed_rng(1)
    S0 = fast_obj.new_game(base)
    W = R.fast_mcts.copy_state(S0)

    def numba_python_game():  # Python から1局: 山札の並べ替え・new_game・rollout
        deck = base[:]
        rng.shuffle(deck)
        S = fast_obj.new_game(deck)
        fast_obj.rollout(S, 0.3)

    def research_python_game():  # 先方の Python 版: RandomAgent（全合法手から一様）
        st = R.state.State.new_game(rng.randrange(1 << 30))
        agent = R.agents.RandomAgent()
        while not st.over:
            st.apply(agent.act(st, rng))

    crng = cc.Rng(1)

    def ours_python_game():  # こちらの binding: legal_moves → apply_trusted（全合法手から一様）
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(crng)
            legal = g.legal_moves()
            g.apply_trusted(int(legal[crng.below(len(legal))]))

    # ウォームアップ（Numba のコンパイル）
    R.rollouts(S0, W, T, P, 2, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free, sc.rec)
    R.copies(S0, W, 2)
    R.games_with_gen(S0, W, T, P, 1, True, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free)
    R.games_with_gen(S0, W, T, P, 1, False, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free)
    numba_python_game()

    # 1局あたりの手数（先方 Python 版・こちら）
    st = R.state.State.new_game(5)
    plies = 0
    while not st.over:
        st.apply(R.agents.RandomAgent().act(st, rng))
        plies += 1
    print(f"research python plies/game (1 game): {plies}")

    # 途中局面（35手目）: 複製と合法手生成の固定点
    mid = R.state.State.new_game(3)
    for _ in range(35):
        mid.apply(R.agents.RandomAgent().act(mid, rng))
    Smid = R.fast_mcts.FastMCTSAgent(n_sims=1).to_fast(mid)
    Wmid = R.fast_mcts.copy_state(Smid)
    g = cc.Game()
    for _ in range(35):
        g.draw_random(crng)
        legal = g.legal_moves()
        g.apply_trusted(int(legal[crng.below(len(legal))]))
    g.draw_random(crng)

    research_pos, ours_pos = policy_positions(rng, 20)

    rows: dict[str, list[float]] = {}
    unit_rows: dict[str, list[float]] = {}

    def add(table, name, v):
        table.setdefault(name, []).append(v)

    for rep in range(args.reps):
        dt, n = timed(research_python_game, args.seconds)
        add(rows, "research python random (uniform over legal moves) games/s", n / dt)
        dt, n = timed(numba_python_game, args.seconds)
        add(rows, "research numba rollout from python (shuffle+new_game+rollout, meeple 0.3) games/s", n / dt)
        k = 2000
        t0 = time.perf_counter()
        moves = R.rollouts(S0, W, T, P, k, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free, sc.rec)
        dt = time.perf_counter() - t0
        add(rows, "research numba rollout loop inside numba (meeple 0.3) games/s", k / dt)
        add(rows, "research numba rollout loop inside numba (meeple 0.3) moves/s", moves / dt)
        dt, n = timed(ours_python_game, args.seconds)
        add(rows, "ours python binding random (uniform over legal moves) games/s", n / dt)

        # 複製
        reps = 20000
        t0 = time.perf_counter()
        for _ in range(reps // 10):
            mid.copy()
        add(unit_rows, "copy: research python State.copy() us", (time.perf_counter() - t0) / (reps // 10) * 1e6)
        t0 = time.perf_counter()
        for _ in range(reps):
            R.fast_mcts.copy_state(Smid)
        add(unit_rows, "copy: research numba copy_state() called from python us", (time.perf_counter() - t0) / reps * 1e6)
        n_in = 200000
        t0 = time.perf_counter()
        R.copies(Smid, Wmid, n_in)
        add(unit_rows, "copy: research numba copy_into loop inside numba us", (time.perf_counter() - t0) / n_in * 1e6)
        t0 = time.perf_counter()
        for _ in range(reps):
            g.copy()
        add(unit_rows, "copy: ours python Game.copy() us", (time.perf_counter() - t0) / reps * 1e6)

        # 合法手生成（全合法手）: 乱択（ミープル 0.3）の対局の全局面
        t0 = time.perf_counter()
        nm = sum(len(st.legal_moves()) for st in research_pos)
        add(unit_rows, f"legal moves: research python legal_moves() over random-game positions "
            f"({nm / len(research_pos):.1f} moves/position) us", (time.perf_counter() - t0) / len(research_pos) * 1e6)
        t0 = time.perf_counter()
        for _ in range(10):
            nm = sum(len(x.legal_moves()) for x in ours_pos)
        add(unit_rows, f"legal moves: ours python legal_moves() over random-game positions "
            f"({nm / len(ours_pos):.1f} moves/position) us", (time.perf_counter() - t0) / len(ours_pos) / 10 * 1e6)
        kg = 3000
        R.fast.seed_rng(11)
        t0 = time.perf_counter()
        R.games_with_gen(S0, W, T, P, kg, False, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free)
        t_base = time.perf_counter() - t0
        R.fast.seed_rng(11)
        t0 = time.perf_counter()
        pos, legal = R.games_with_gen(S0, W, T, P, kg, True, sc.stamp, sc.stamp_box, sc.out_cell, sc.out_g, sc.free)
        t_gen = time.perf_counter() - t0
        add(unit_rows, f"legal moves: research numba gen_placements+piece_free over random-game positions "
            f"({legal / pos:.1f} moves/position) us", (t_gen - t_base) / pos * 1e6)
        print(f"rep {rep} done", flush=True)

    print("throughput (median of reps)")
    median_table(rows, "")
    print("per call")
    median_table(unit_rows, "")

    # 局面のメモリ
    nbytes = sum(a.nbytes for a in Smid)
    print(f"memory: research numba state arrays total {nbytes} bytes ({', '.join(str(a.nbytes) for a in Smid)})")
    print(f"memory: research python State deep size at ply 35 (excluding shared tileset) {deep_size(mid)} bytes")
    print(f"memory: ours snapshot() {len(g.snapshot())} bytes (sizeof(State) in C++)")


def policy_positions(rng: random.Random, games: int) -> tuple[list, list]:
    """先方のロールアウトと同じ方針（配置は一様、手持ちがあれば確率 0.3 でミープル）で打った対局の全局面（置く前）。"""
    research, ours = [], []
    for k in range(games):
        st = R.state.State.new_game(500 + k)
        while not st.over:
            research.append(st.copy())
            moves = st.legal_moves()
            places = [m for m in moves if m.piece is None]
            p = rng.choice(places)
            pieces = [m for m in moves if m.piece is not None and m[:3] == p[:3]]
            st.apply(rng.choice(pieces) if pieces and rng.random() < 0.3 else p)
    crng = cc.Rng(500)
    for _ in range(games):
        g = cc.Game()
        while True:
            g.draw_random(crng)
            ours.append(g.copy())
            moves = g.legal_moves().tolist()
            places = [m for m in moves if m & 15 == 0]
            p = places[crng.below(len(places))]
            pieces = [m for m in moves if m & 15 and m >> 4 == p >> 4]
            g.apply(pieces[crng.below(len(pieces))] if pieces and rng.random() < 0.3 else p)
            if g.phase == cc.OVER:
                break
    return research, ours


def deep_size(obj, seen=None) -> int:
    """再帰で sys.getsizeof を合計する（共有のタイル表 ts は除く）。"""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(deep_size(x, seen) for x in obj)
    elif hasattr(obj, "__dict__"):
        size += sum(deep_size(v, seen) for k, v in vars(obj).items() if k != "ts")
    return size


# ---- 2. 探索 ------------------------------------------------------------------------------------

PLIES = (10, 30, 50)


def research_positions(count: int) -> list:
    """先方の Python 版で、貪欲法（meeple_cost 0.5）で進めた 10・30・50 手目の局面（Numba の状態に変換）。"""
    agent = R.fast_mcts.FastMCTSAgent(n_sims=1)
    rng = random.Random(2)
    out = []
    seed = 0
    while len(out) < count:
        st = R.state.State.new_game(1000 + seed)
        seed += 1
        target = PLIES[len(out) % len(PLIES)]
        greedy = R.agents.GreedyAgent()
        for _ in range(target):
            st.apply(greedy.act(st, rng))
        if not st.over:
            out.append(agent.to_fast(st))
    return out


def ours_positions(count: int) -> list:
    rng = cc.Rng(2)
    out = []
    while len(out) < count:
        g = cc.Game()
        target = PLIES[len(out) % len(PLIES)]
        for _ in range(target):
            g.draw_random(rng)
            g.apply(cc.greedy_move(g, rng, 0.0, 0.5))
        g.draw_random(rng)
        if g.phase == cc.AWAIT_MOVE:
            out.append(g)
    return out


RESEARCH_CONFIGS = {
    "fmcts sims=2000 eval=champion depth=0 (linear eval only)": dict(n_sims=2000),
    "fmcts sims=2000 eval=champion depth=10 (self-play loop)": dict(n_sims=2000, rollout_depth=10),
    "fmcts sims=12000 eval=champion depth=10 (README strongest)": dict(n_sims=12000, rollout_depth=10),
}


def _research_job(job) -> tuple[int, float]:
    research, cfg, eval_path, n_pos, seed = job
    if R is None:
        load_research(research)
    agent = R.fast_mcts.FastMCTSAgent(eval_path=eval_path, **cfg)
    positions = research_positions(n_pos)
    R.fast.seed_rng(seed)
    agent.choose(positions[0])  # ウォームアップ
    t0 = time.perf_counter()
    for S in positions:
        agent.choose(S)
    return len(positions) * cfg["n_sims"], time.perf_counter() - t0


def fixed_eval(batch):
    g = batch["globals"].astype(np.float64)
    values = np.tanh((g[:, 55] - g[:, 56]) / 10.0).astype(np.float32)
    n = np.diff(batch["legal_offsets"])
    return np.repeat(1.0 / np.maximum(n, 1), n).astype(np.float32), values


def ours_search(games, sims: int, threads: int, slots: int) -> tuple[int, float]:
    """slots 局を同時に、各局面を sims 回ずつ探索する（局面を順に割り当てる）。決まった評価器（numpy）。"""
    s = cc.SearchSession(cc.SearchConfig(slots=slots, threads=threads))
    queue = list(range(len(games)))
    for slot in range(min(slots, len(queue))):
        s.set_root(slot, games[queue.pop()], sims, False, slot)
    t0 = time.perf_counter()
    while not s.all_done():
        for slot in s.apply(*fixed_eval(s.collect())).tolist():
            if queue:
                s.set_root(slot, games[queue.pop()], sims, False, slot)
    return len(games) * sims, time.perf_counter() - t0


def search(args) -> None:
    eval_path = os.path.join(os.path.abspath(args.research), "models", "eval_champion.npy")
    games = ours_positions(args.positions)
    ours_search(games[:4], 50, args.threads, 4)  # ウォームアップ
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    if pool:  # ワーカーの立ち上げと Numba の読み込みを済ませる
        list(pool.map(_research_job, [(args.research, dict(n_sims=50), eval_path, 1, i) for i in range(args.workers)]))
    else:
        _research_job((args.research, dict(n_sims=50), eval_path, 1, 0))
    rows: dict[str, list[float]] = {}
    per_move: dict[str, list[float]] = {}
    for rep in range(args.reps):
        for name, cfg in RESEARCH_CONFIGS.items():
            if cfg["n_sims"] > 2000 and args.workers > 1:
                continue  # 最強設定は1コアの1手の時間だけ
            n_pos = args.positions if cfg["n_sims"] <= 2000 else max(3, args.positions // 4)
            jobs = [(args.research, cfg, eval_path, n_pos, 100 * rep + w) for w in range(args.workers)]
            t0 = time.perf_counter()
            res = list(pool.map(_research_job, jobs)) if pool else [_research_job(jobs[0])]
            wall = time.perf_counter() - t0
            # 各ワーカーの中の計測（局面の生成を除く）から: 合計の探索数 / 最も遅いワーカーの時間
            sims = sum(r[0] for r in res)
            busy = max(r[1] for r in res)
            rows.setdefault(f"research {name} x{args.workers} proc: sims/s", []).append(sims / busy)
            per_move.setdefault(f"research {name}: s/move (per process)", []).append(
                statistics.mean(r[1] for r in res) / n_pos)
            print(f"  ({name}: wall {wall:.1f}s incl. position setup)", flush=True)
        for slots in sorted({1, args.slots}):
            n_games = len(games) if slots > 1 else max(3, len(games) // 4)
            batch = games[:n_games] if slots == 1 else games * -(-2 * slots // len(games))  # slot の約2倍の局面
            sims, dt = ours_search(batch, args.sims, args.threads, slots)
            rows.setdefault(f"ours SearchSession sims={args.sims} fixed eval threads={args.threads} slots={slots}: sims/s",
                            []).append(sims / dt)
            if slots == 1:
                per_move.setdefault(f"ours sims={args.sims} slots=1 threads={args.threads}: s/move", []).append(dt / n_games)
        print(f"rep {rep} done", flush=True)
    print("search throughput (median of reps)")
    median_table(rows, "")
    print("per move")
    median_table(per_move, "")
    if pool:
        pool.shutdown()


# ---- 3. 先方の自己対戦（1試行の見積もり） --------------------------------------------------------


def selfplay(args) -> None:
    eval_path = os.path.join(os.path.abspath(args.research), "models", "eval_champion.npy")
    kw = dict(n_sims=2000, eval_path=eval_path, rollout_depth=10)  # selfplay_loop.Config の既定（reselect なし）
    R.selfplay.generate(dict(kw, n_sims=20), args.workers, args.workers, seed=1)  # ウォームアップ
    for rep in range(args.reps):
        t0 = time.perf_counter()
        X, y = R.selfplay.generate(kw, args.games, args.workers, seed=100_000 + rep)
        dt = time.perf_counter() - t0
        print(f"research self-play {args.games} games (2000 sims/move, depth=10, workers={args.workers}): "
              f"{dt:.1f} s, {len(y)} positions -> 200 games ~ {dt * 200 / args.games / 60:.1f} min", flush=True)
        dt, moves = ours_selfplay(200, 2000, args.threads)
        print(f"ours self-play 200 games (2000 sims/move, fixed eval, no network, threads={args.threads}): "
              f"{dt:.1f} s, {moves} moves", flush=True)


def ours_selfplay(games: int, sims: int, threads: int) -> tuple[float, int]:
    """games 局を同時に打つ（各手 sims 回の探索、決まった評価器、最多訪問の手）。(秒, 手数) を返す。"""
    rng = cc.Rng(7)
    s = cc.SearchSession(cc.SearchConfig(slots=games, threads=threads))
    boards = [cc.Game() for _ in range(games)]
    moves = 0
    t0 = time.perf_counter()
    for i, g in enumerate(boards):
        g.draw_random(rng)
        s.set_root(i, g, sims, True, i)
    while not s.all_done():
        for i in s.apply(*fixed_eval(s.collect())).tolist():
            g = boards[i]
            g.apply_trusted(int(s.root_moves(i)[int(np.argmax(s.root_visits(i)))]))
            moves += 1
            if g.phase != cc.OVER:
                g.draw_random(rng)
                s.set_root(i, g, sims, True, moves)
    return time.perf_counter() - t0, moves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("part", choices=["engine", "search", "selfplay"])
    ap.add_argument("--research", default=os.path.join(os.path.dirname(__file__), "..", "..", "carcassonne-research"))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--positions", type=int, default=12, help="探索: 局面の数（10・30・50 手目を同数）")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--games", type=int, default=8)
    args = ap.parse_args()
    load_research(args.research)
    print(f"part={args.part} args={vars(args)}")
    {"engine": engine, "search": search, "selfplay": selfplay}[args.part](args)


if __name__ == "__main__":
    main()
