// ccarcassonne の WASM の薄い包み（docs/WASM.md「JS の包み」）。C の境界を型付き配列と素の値で呼べるようにするだけ。
import createCcarcassonneCore from "./ccarcassonne_core.mjs";

export const AWAIT_DRAW = 0, AWAIT_MOVE = 1, OVER = 2;
export const PROVEN_WIN = 0, PROVEN_LOSS = 1, SOLVED = 2, TIMEOUT = 3, UNPROVEN = 4;
const SYM_MODES = { none: 0, search: 1, leaf: 2 };
const CONFIG_DEFAULTS = {
  slots: 1, leafBatch: 8, cPuct: 0.25, fpuReduction: 0.2, vlPenalty: 1.0, pwC: 1.0, pwAlpha: 0.5,
  dirichletTotalAlpha: 10.83, dirichletEpsilon: 0.25, symMode: "search", tokenMultiple: 32, rootExpandAll: false,
};

export function packMove(x, y, rot, slot) {
  return ((((y + 128) << 8) | (x + 128)) << 6 | (rot << 4) | slot) >>> 0;
}
export function unpackMove(move) {
  const cell = move >>> 6;
  return [(cell & 0xff) - 128, (cell >>> 8) - 128, (move >>> 4) & 3, move & 15];
}

// 64bit の seed（number か BigInt）を下位・上位の32bit へ。
function splitSeed(seed) {
  const b = BigInt(seed);
  return [Number(b & 0xffffffffn) >>> 0, Number((b >> 32n) & 0xffffffffn) >>> 0];
}

export async function loadCcarcassonne(moduleOptions = {}) {
  const M = await createCcarcassonneCore(moduleOptions);
  // メモリが伸びると HEAP* が作り直されるので、毎回 M から引く。
  const u8 = (p, n) => M.HEAPU8.subarray(p, p + n);
  const i32 = (p, n) => M.HEAP32.subarray(p >> 2, (p >> 2) + n);
  const u32 = (p, n) => M.HEAPU32.subarray(p >> 2, (p >> 2) + n);
  const f32 = (p, n) => M.HEAPF32.subarray(p >> 2, (p >> 2) + n);
  const check = (r) => {
    if (r < 0) throw new Error(M.UTF8ToString(M._cc_last_error()));
    return r;
  };
  const checkPtr = (p) => {
    if (!p) throw new Error(M.UTF8ToString(M._cc_last_error()));
    return p;
  };

  const stateSize = M._cc_state_size();

  // 束の view（docs/WASM.md「観測と網の入出力」）。次にエンジンを呼ぶまで有効。
  function batchView(ptr) {
    const L = i32(M._cc_batch_layout(ptr), 14).slice();
    const [n, t] = L;
    const nLegal = i32(L[7], n + 1)[n];
    return {
      n, t,
      tokens: f32(L[2], n * t * 88), coords: i32(L[3], n * t * 2), nTokens: i32(L[4], n), globals: f32(L[5], n * 60),
      legalIds: i32(L[6], nLegal), legalOffsets: i32(L[7], n + 1), phase: u8(L[8], n), sym: u8(L[9], n),
      policy: f32(L[10], n * t * 56), value: f32(L[11], n), priors: f32(L[12], nLegal), values: f32(L[13], n),
    };
  }
  // 網の出力を束へ写す。
  function writeLogits(view, policy, value) {
    if (policy.length !== view.policy.length || value.length !== view.value.length)
      throw new Error(`網の出力の形が違う（policy ${policy.length}/${view.policy.length}、value ${value.length}/${view.value.length}）`);
    view.policy.set(policy);
    view.value.set(value);
  }

  class Game {
    constructor(sym = 0, ptr = 0) { this.ptr = ptr || checkPtr(M._cc_game_new(sym)); }
    copy() { return new Game(0, M._cc_game_copy(this.ptr)); }
    // Python の Game.snapshot() のバイト列（Uint8Array）から。大きさが違えば例外。
    static fromSnapshot(bytes) {
      const p = M._malloc(bytes.length || 1);
      M.HEAPU8.set(bytes, p);
      const g = M._cc_game_from_snapshot(p, bytes.length);
      M._free(p);
      return new Game(0, checkPtr(g));
    }
    // 局面のバイト列（写し。Python の Game.from_snapshot に渡せる）。
    snapshot() { return u8(this.ptr, stateSize).slice(); }
    free() { M._cc_game_free(this.ptr); this.ptr = 0; }
    // 引いた種類を渡す。true: 引いた（AWAIT_MOVE）、false: 置けないので捨てた。
    draw(type) { return check(M._cc_game_draw(this.ptr, type)) === 1; }
    // 山札の残りから一様に1枚引き、置けなければ捨てて繰り返す（ルールどおり）。引いた種類（終局なら -1）を返す。
    drawRandom(random = Math.random) {
      while (this.phase === AWAIT_DRAW) {
        const rem = this.info().remaining;
        let k = Math.floor(random() * rem.reduce((a, b) => a + b, 0));
        let type = 0;
        while (k >= rem[type]) k -= rem[type++];
        if (this.draw(type)) return type;
      }
      return -1;
    }
    get phase() { return i32(M._cc_game_info(this.ptr), 1)[0]; }
    legalMoves() { const n = M._cc_game_legal(this.ptr); return u32(M._cc_out_u32(), n).slice(); }
    apply(move) { check(M._cc_game_apply(this.ptr, move >>> 0)); }
    // 検証なし。先方の履歴の再生だけに使う（docs/WASM.md「先方の履歴の再生」）
    applyTrusted(move) { M._cc_game_apply_trusted(this.ptr, move >>> 0); }
    info() {
      const a = i32(M._cc_game_info(this.ptr), 34);
      return {
        phase: a[0], player: a[1], curType: a[2], scores: [a[3], a[4]], supply: [a[5], a[6]],
        projected: [a[7], a[8]], nTiles: a[9], remaining: Array.from(a.subarray(10, 34)),
      };
    }
    // 終局の勝者 0・1（同点は後手の 1。docs/RULES.md「勝敗」）。終局でなければ例外。
    winner() { return check(M._cc_game_winner(this.ptr)); }
    // [n*4] の x・y・type・rot（置いた順）
    tiles() { const n = M._cc_game_tiles(this.ptr); return i32(M._cc_out_i32(), n * 4).slice(); }
    // [n*4] の player・x・y・slot
    meeples() { const n = M._cc_game_meeples(this.ptr); return i32(M._cc_out_i32(), n * 4).slice(); }
  }

  // 探索なしで網だけで指す用の符号化と後処理。
  class Observer {
    constructor() { this.ptr = M._cc_batch_new(); }
    free() { M._cc_batch_free(this.ptr); this.ptr = 0; }
    encode(game, sym = 0, multiple = 32) {
      check(M._cc_encode(this.ptr, game.ptr, sym, multiple));
      return batchView(this.ptr);
    }
    // 網の出力（logit）→ 合法手の priors（gen_moves の順、写し）と価値（[-1, 1]）。
    postprocess(policy, value) {
      writeLogits(batchView(this.ptr), policy, value);
      M._cc_batch_postprocess(this.ptr);
      const v = batchView(this.ptr);
      return { priors: v.priors.slice(), values: v.values.slice() };
    }
  }

  class SearchSession {
    constructor(config = {}) {
      const c = { ...CONFIG_DEFAULTS, ...config };
      for (const k of Object.keys(config)) if (!(k in CONFIG_DEFAULTS)) throw new Error(`未知の設定: ${k}`);
      if (!(c.symMode in SYM_MODES)) throw new Error('symMode は "none"・"search"・"leaf"');
      this.ptr = checkPtr(M._cc_session_new(c.slots, c.leafBatch, c.cPuct, c.fpuReduction, c.vlPenalty, c.pwC, c.pwAlpha,
        c.dirichletTotalAlpha, c.dirichletEpsilon, SYM_MODES[c.symMode], c.tokenMultiple, c.rootExpandAll ? 1 : 0));
      this.batch = M._cc_session_batch(this.ptr);
    }
    free() { M._cc_session_free(this.ptr); this.ptr = 0; }
    setRoot(slot, game, simulations, { noise = false, seed = 0 } = {}) {
      const [lo, hi] = splitSeed(seed);
      check(M._cc_session_set_root(this.ptr, slot, game.ptr, simulations, noise ? 1 : 0, lo, hi));
    }
    allDone() { return M._cc_session_all_done(this.ptr) !== 0; }
    // 葉を集めて束（view）を返す。b.n === 0 でも applyLogits / apply を呼ぶ。
    collect() { check(M._cc_session_collect(this.ptr)); return batchView(this.batch); }
    // 網の生の出力（policy [n,t,56]・value [n] の logit）を渡す。この apply で探索を終えた slot（写し）を返す。
    applyLogits(policy, value) {
      writeLogits(batchView(this.batch), policy, value);
      const k = check(M._cc_session_apply_logits(this.ptr));
      return i32(M._cc_session_finished(this.ptr), k).slice();
    }
    // 低水準: 合法手の priors（legalIds の並び）と価値（[-1, 1]）を渡す。
    apply(priors, values) {
      const v = batchView(this.batch);
      if (priors.length !== v.priors.length || values.length !== v.values.length) throw new Error("priors・values の長さが違う");
      v.priors.set(priors);
      v.values.set(values);
      const k = check(M._cc_session_apply(this.ptr));
      return i32(M._cc_session_finished(this.ptr), k).slice();
    }
    // 根の統計（写し）。探索の途中でも読める（済んだ探索数・訪問数・Q）。
    root(slot) {
      const n = check(M._cc_session_root(this.ptr, slot));
      const L = i32(M._cc_session_root_layout(this.ptr), 4).slice();
      return {
        moves: u32(L[0], n).slice(), visits: i32(L[1], n).slice(), q: f32(L[2], n).slice(), priors: f32(L[3], n).slice(),
        value: M._cc_session_root_value(this.ptr, slot), rawValue: M._cc_session_root_raw_value(this.ptr, slot),
        simulations: M._cc_session_simulations(this.ptr, slot), bestMove: M._cc_session_best_move(this.ptr, slot),
      };
    }
    simulations(slot) { return check(M._cc_session_simulations(this.ptr, slot)); }
  }

  // 終盤の読み切り（1スレッド）。maxMs・maxNodes の 0 は無制限。
  // moves は根で読む手（Python の moves。空なら全合法手）。
  function solve(game, { maxMs = 0, maxNodes = 0, exact = true, scoreDiff = true, moves = [] } = {}) {
    const p = M._malloc(4 * moves.length || 4);
    u32(p, moves.length).set(moves);
    const r0 = M._cc_solve(game.ptr, maxMs, maxNodes, exact ? 1 : 0, scoreDiff ? 1 : 0, p, moves.length);
    M._free(p);
    const status = check(r0);
    const r = M.HEAPF64.subarray(M._cc_solve_result() >> 3, (M._cc_solve_result() >> 3) + 5);
    return { status, bestMove: r[0], winProb: r[1], expectedScoreDiff: r[2], nodes: r[3], elapsedMs: r[4] };
  }

  return {
    module: M, Game, Observer, SearchSession, solve, packMove, unpackMove,
    fingerprint: M.UTF8ToString(M._cc_fingerprint()), observationVersion: M._cc_observation_version(),
    rulesVersion: M._cc_rules_version(), stateSize,
    numRot: (type) => check(M._cc_num_rot(type)),
    typeCount: (type) => check(M._cc_type_count(type)),
    slotOfPiece: (type, rot, piece) => M._cc_slot_of_piece(type, rot, piece),
    pieceOfSlot: (type, rot, slot) => M._cc_piece_of_slot(type, rot, slot),
  };
}
