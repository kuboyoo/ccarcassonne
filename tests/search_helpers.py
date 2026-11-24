"""木探索のテスト用の補助（docs/SEARCH.md §4）。決まった評価器・探索の回し方・素朴な全探索・対局。"""

import numpy as np

import ccarcassonne as cc

SCALE = 10.0


def fixed_eval(batch):
    """一様な事前確率と、観測の「今終局したときの得点差」（手番側 − 相手）から作った価値。sym に依らない。"""
    g = batch["globals"].astype(np.float64)
    values = np.tanh((g[:, 55] - g[:, 56]) / SCALE).astype(np.float32)
    n = np.diff(batch["legal_offsets"])
    priors = np.repeat(1.0 / np.maximum(n, 1), n).astype(np.float32)
    return priors, values


def run(session, evaluate=fixed_eval, check=False, slots=()):
    """探索中の slot がなくなるまで collect/apply を回す。終えた slot の一覧（終えた順）を返す。"""
    finished = []
    while not session.all_done():
        batch = session.collect()
        priors, values = evaluate(batch)
        finished += session.apply(priors, values).tolist()
        for s in slots if check else ():
            session.check_tree(s)
    return finished


def search(game, simulations, seed=1, noise=False, evaluate=fixed_eval, **config):
    """1局面を探索した SearchSession（slot 0）を返す。"""
    session = cc.SearchSession(cc.SearchConfig(**config))
    session.set_root(0, game, simulations, noise, seed)
    run(session, evaluate, check=True, slots=[0])
    return session


def root_stats(session, slot):
    return dict(moves=session.root_moves(slot), visits=session.root_visits(slot), q=session.root_q(slot),
                priors=session.root_priors(slot), value=session.root_value(slot),
                raw=session.root_raw_value(slot), sims=session.simulations(slot))


def best_move(session, slot):
    return int(session.root_moves(slot)[int(np.argmax(session.root_visits(slot)))])


# ---- 素朴な全探索（期待値つきの最大最小。引きは厳密な確率） --------------------------------


class Discard(Exception):
    """捨てが起きる局面（探索の近似と食い違うので使わない）。"""


def outcome(g, player):
    s = g.scores
    return float(np.sign(s[player] - s[1 - player]))


def exact_moves(g):
    """AWAIT_MOVE の局面 g の各合法手の厳密な値（g の手番から見た値）。"""
    return {m: -chance_value(_after(g, m)) for m in g.legal_moves().tolist()}


def _after(g, m):
    c = g.copy()
    c.apply_trusted(m)
    return c


def chance_value(c):
    """置いた直後の局面 c の値（c の手番から見た値）。"""
    if c.phase == cc.OVER:
        return outcome(c, c.player)
    types, weights = c.chance_outcomes()
    if int(weights.sum()) != sum(c.remaining):
        raise Discard
    total = 0.0
    for t, w in zip(types.tolist(), weights.tolist()):
        d = c.copy()
        d.draw(t)
        total += w * max(exact_moves(d).values())
    return total / float(weights.sum())


def endgame_positions(r, count, seed, max_moves=10**9, keep=lambda values: True):
    """山札の残りが r 枚の AWAIT_MOVE の局面（捨てが起きず、値の表が keep を満たすもの）を count 個。値の表を添えて返す。"""
    rng = cc.Rng(seed)
    out = []
    while len(out) < count:
        g = cc.Game()
        while g.phase != cc.OVER:
            g.draw_random(rng)
            if sum(g.remaining) == r:
                break
            g.apply(cc.greedy_move(g, rng, 0.3, 1.0))
        if g.phase != cc.AWAIT_MOVE or sum(g.remaining) != r or len(g.legal_moves()) > max_moves:
            continue
        try:
            values = exact_moves(g)
        except Discard:
            continue
        if keep(values):
            out.append((g, values))
    return out


# ---- 対局 ------------------------------------------------------------------------------


def play_match(n_games, seed, players, simulations=200):
    """先後半々で n_games 局打ち、players[0] 側の (勝ち, 引き分け, 負け) を返す。

    players[k] は "greedy"（meeple_cost=0）・"random"（全合法手から一様）・SearchConfig の dict。探索側は最多訪問の手を指す。
    局 i は players[0] が席 i % 2。探索の側は局ごとの slot を使う（局数ぶんの slot）。
    """
    rng = cc.Rng(seed)
    games = [cc.Game() for _ in range(n_games)]
    seat_of = [[(i + k) % 2 for i in range(n_games)] for k in range(2)]  # players[k] の局 i での席
    sessions = [None if isinstance(p, str) else cc.SearchSession(cc.SearchConfig(slots=n_games, **p)) for p in players]
    rooted = [[False] * n_games for _ in players]
    while any(g.phase != cc.OVER for g in games):
        for i, g in enumerate(games):
            if g.phase == cc.AWAIT_DRAW:
                g.draw_random(rng)
            if g.phase != cc.AWAIT_MOVE:
                continue
            k = 0 if seat_of[0][i] == g.player else 1
            if players[k] == "greedy":
                g.apply(cc.greedy_move(g, rng))
            elif players[k] == "random":
                g.apply(cc.greedy_move(g, rng, 1.0))
            elif not rooted[k][i]:
                sessions[k].set_root(i, g, simulations, False, rng.below(1 << 30))
                rooted[k][i] = True
        for k, s in enumerate(sessions):
            if s is None or s.all_done():
                continue
            batch = s.collect()
            for i in s.apply(*fixed_eval(batch)).tolist():
                games[i].apply(best_move(s, i))
                rooted[k][i] = False
    res = [0, 0, 0]
    for i, g in enumerate(games):
        me = seat_of[0][i]
        res[1 - int(outcome(g, me))] += 1
    return tuple(res)
