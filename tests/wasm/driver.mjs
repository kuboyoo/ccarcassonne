// WASM のテストの node 側（docs/WASM.md「テスト」。tests/test_wasm.py が呼ぶ）。
// 使い方: node driver.mjs <build/wasm の場所>  （標準入力に JSON {cmd, ...}、標準出力に JSON）
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const dir = path.resolve(process.argv[2]);
const { loadCcarcassonne } = await import(pathToFileURL(path.join(dir, "ccarcassonne.mjs")));
const cc = await loadCcarcassonne();
const req = JSON.parse(readFileSync(0, "utf8"));

const sha = (...arrays) => {
  const h = createHash("sha1");
  for (const a of arrays) h.update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  return h.digest("hex");
};
const bits = (a) => Array.from(new Uint32Array(Float32Array.from(a).buffer));
const bit = (x) => bits([x])[0];

// 手順 turns（[{d: 引きの種類の列, m: 手（-1 は置かない）}]）を再生する。
function replay(turns) {
  const g = new cc.Game();
  for (const { d, m } of turns) {
    for (const t of d) g.draw(t);
    if (m >= 0) g.apply(m);
  }
  return g;
}

// 決まった評価器（tests/test_wasm.py の fixed_eval と同じ式。float32 で厳密）
function fixedEval(b) {
  const priors = new Float32Array(b.legalIds.length), values = new Float32Array(b.n);
  for (let i = 0; i < b.n; i++) {
    const lo = b.legalOffsets[i], hi = b.legalOffsets[i + 1];
    priors.fill(Math.fround(1 / (hi - lo)), lo, hi);
    const d = b.globals[i * 60 + 55] - b.globals[i * 60 + 56];
    values[i] = Math.min(1, Math.max(-1, d / 32));
  }
  return [priors, values];
}

// 決まった「網」（tests/test_wasm.py の fixed_net と同じ式。logit は float32 で厳密）
function fixedNet(b) {
  const policy = new Float32Array(b.n * b.t * 56), value = new Float32Array(b.n);
  for (let i = 0; i < b.n; i++) {
    for (let k = 0; k < b.t; k++)
      for (let j = 0; j < 56; j++) {
        const tok = b.tokens[(i * b.t + k) * 88 + (j % 88)];
        policy[(i * b.t + k) * 56 + j] = (((tok * 7 + j * 3 + k * 5) % 23) - 11) / 4;
      }
    value[i] = (b.globals[i * 60 + 55] - b.globals[i * 60 + 56]) / 8 + ((b.nTokens[i] % 5) - 2) / 4;
  }
  return [policy, value];
}

// ある局面の点の記録（info・タイル・ミープル・合法手・観測）。sym は観測の対称。
function point(g, sym) {
  const out = { info: Object.values(g.info()).flat() };
  out.tiles = sha(g.tiles());
  out.meeples = sha(g.meeples());
  const legal = g.legalMoves();
  out.n_legal = legal.length;
  out.legal = sha(legal);
  if (g.phase === 2) out.winner = g.winner();
  if (g.phase !== 2) {
    const b = obs.encode(g, sym, 32);
    out.t = b.t;
    out.obs = sha(b.tokens, b.coords, b.nTokens, b.globals, b.legalIds, b.legalOffsets);
  }
  return out;
}
const obs = new cc.Observer();

const commands = {
  // 対局の再生と毎点の記録（native とのビット一致）
  replay({ games }) {
    return {
      fingerprint: cc.fingerprint,
      version: cc.observationVersion,
      rules_version: cc.rulesVersion,
      games: games.map((turns) => {
        const g = new cc.Game(), pts = [];
        for (const { d, m } of turns) {
          for (const t of d) g.draw(t);
          if (g.phase === 1) pts.push(point(g, pts.length % 8));
          if (m >= 0) {
            g.apply(m);
            pts.push(point(g, pts.length % 8));
          }
        }
        g.free();
        return pts;
      }),
    };
  },

  // 探索（決まった評価器か、決まった網＋後処理）
  search({ cases }) {
    return cases.map(({ turns, config, simulations, noise, seed, evaluator, slots_used }) => {
      const g = replay(turns);
      const s = new cc.SearchSession(config);
      for (const slot of slots_used) s.setRoot(slot, g, simulations, { noise, seed: seed + slot });
      let rounds = 0;
      while (!s.allDone()) {
        const b = s.collect();
        if (evaluator === "fixed") s.apply(...fixedEval(b));
        else s.applyLogits(...fixedNet(b));
        rounds++;
      }
      const out = slots_used.map((slot) => {
        const r = s.root(slot);
        return {
          moves: Array.from(r.moves), visits: Array.from(r.visits), q: bits(r.q), priors: bits(r.priors),
          value: bit(r.value), raw: bit(r.rawValue), sims: r.simulations, best: r.bestMove,
        };
      });
      s.free();
      g.free();
      return { slots: out, rounds };
    });
  },

  // 単一局面の符号化と後処理（priors・価値の float32 のビット）
  postprocess({ cases }) {
    return cases.map(({ turns, sym }) => {
      const g = replay(turns);
      const b = obs.encode(g, sym, 32);
      const [policy, value] = fixedNet(b);
      const { priors, values } = obs.postprocess(policy, value);
      g.free();
      return { priors: bits(priors), value: bit(values[0]) };
    });
  },

  // 探索の途中の進み具合（collect/apply を1回ずつ回し、毎回 root を読む）
  progress({ turns, config, simulations, seed }) {
    const g = replay(turns);
    const s = new cc.SearchSession(config);
    s.setRoot(0, g, simulations, { seed });
    const sims = [];
    let maxMs = 0;
    while (!s.allDone()) {
      const t0 = performance.now();
      const b = s.collect();
      s.apply(...fixedEval(b));
      maxMs = Math.max(maxMs, performance.now() - t0);
      const r = s.root(0);
      sims.push([r.simulations, r.visits.reduce((a, v) => a + v, 0)]);
    }
    return { sims, maxMs, heapBytes: cc.module.HEAPU8.length };
  },

  // 読み切り（局面は snapshot の hex）
  solve({ cases }) {
    return cases.map(({ snap, ...opts }) => {
      const g = cc.Game.fromSnapshot(Buffer.from(snap, "hex"));
      const r = cc.solve(g, opts);
      g.free();
      return { status: r.status, best: r.bestMove, win: r.winProb, diff: r.expectedScoreDiff, nodes: r.nodes, ms: r.elapsedMs };
    });
  },

  // スナップショットの復元と取り出し（points は sym ごとの記録、back は WASM から取り出した hex）
  snapshot({ snaps, bad }) {
    const out = snaps.map((hex, i) => {
      const g = cc.Game.fromSnapshot(Buffer.from(hex, "hex"));
      const r = { point: point(g, i % 8), back: Buffer.from(g.snapshot()).toString("hex") };
      g.free();
      return r;
    });
    const errors = bad.map((hex) => {
      try { cc.Game.fromSnapshot(Buffer.from(hex, "hex")); return null; } catch (e) { return e.message; }
    });
    return { out, errors, size: cc.stateSize };
  },

  // 検証つき apply が拒む手を applyTrusted で適用する（局面は snapshot の hex）
  trusted({ snap, move }) {
    const g = cc.Game.fromSnapshot(Buffer.from(snap, "hex"));
    let rejected = false;
    try { g.apply(move); } catch (e) { rejected = true; }
    g.applyTrusted(move);
    const r = { rejected, point: point(g, 0) };
    g.free();
    return r;
  },

  // 先方の JS エンジンとの一致（先方の山札で乱択の対局を両方で進める）
  async research({ researchDir, seeds, meepleProbs }) {
    const require = createRequire(import.meta.url);
    const api = require(path.join(researchDir, "web", "carcassonne_engine.js"));
    const data = require(path.join(researchDir, "docs", "play_data.js"));
    const { ResearchBridge } = await import(pathToFileURL(path.join(dir, "research.mjs")));
    const engine = new api.Engine(data.tables);
    const bridge = new ResearchBridge(cc, api, engine);
    // 描画の表（PLAY_DATA.tiles）の id と向きの数
    const tiles = data.tiles.map((t) => [t.id, t.count, t.variants.length]);
    const rng = new api.Rng(12345);
    const mismatches = [];
    let moves = 0, discards = 0, meeplesPlaced = 0, onlyTheirs = 0, diffPositions = 0, trusted = 0;
    const finals = [];
    // 先方のエンジンでタイルだけ置いた後、断片 piece の地物にミープルがいるか（docs/RULES.md「占有の判定」。先方自身の状態で）
    const taken = (S, [cell, g, piece]) => {
      const X = api.copyState(S);
      engine.placeTile(X, cell, g);
      const r = api.find(X.parent, (X.grid[cell] - 1) * engine.P + piece);
      return X.meep[r * 2] + X.meep[r * 2 + 1] > 0;
    };
    for (const seed of seeds) {
      const meepleProb = meepleProbs[seed % meepleProbs.length];
      const S = engine.newGame(engine.shuffledDeck(seed));
      const g = new cc.Game();
      let drawIndex = 0;
      const sync = () => {
        const taken = bridge.drawsSince(S, drawIndex);
        drawIndex = S.sc[api.SC_DRAW];
        for (const t of taken) {
          if (g.phase !== 0) break;
          if (!g.draw(t)) discards++;
        }
      };
      const bad = (what, detail) => { if (mismatches.length < 20) mismatches.push({ seed, ply: moves, what, detail }); };
      sync();
      while (S.sc[api.SC_OVER] === 0) {
        const info = g.info();
        if (g.phase !== 1 || info.curType !== S.sc[api.SC_CUR]) { bad("引き", [g.phase, info.curType, S.sc[api.SC_CUR]]); break; }
        // 合法手の差は「先方だけが合法」で、先方でタイルだけ置いた後にその地物にミープルがいる手に限る
        const theirsRaw = engine.legalMoves(S);
        const theirs = new Set(theirsRaw.map((m) => bridge.toMove(m)));
        const ours = new Set(g.legalMoves());
        const extra = theirsRaw.filter((m) => !ours.has(bridge.toMove(m)));
        const onlyOurs = [...ours].filter((m) => !theirs.has(m));
        if (onlyOurs.length > 0 || extra.some((m) => m[2] < 0 || !taken(S, m))) {
          bad("合法手", { onlyTheirs: extra.map((m) => cc.unpackMove(bridge.toMove(m))), onlyOurs: onlyOurs.map(cc.unpackMove) });
          break;
        }
        onlyTheirs += extra.length;
        diffPositions += extra.length > 0;
        // 先方の乱択（配置は一様、ミープルは確率 meepleProb）で選び、こちらへ変換して両方を進める
        engine.rng = rng;
        const m = engine.randomMove(S, meepleProb);
        const mv = bridge.toMove(m);
        const back = bridge.fromMove(mv, info.curType);
        if (back[0] !== m[0] || back[1] !== m[1] || back[2] !== m[2]) { bad("逆変換", [m, back]); break; }
        meeplesPlaced += m[2] >= 0;
        engine.applyMove(S, m[0], m[1], m[2]);
        if (ours.has(mv)) g.apply(mv);
        else {
          g.applyTrusted(mv);  // 先方の履歴の再生（docs/WASM.md「先方の履歴の再生」）
          trusted++;
        }
        moves++;
        sync();
        const after = g.info();
        const sc = [S.sc[api.SC_S0], S.sc[api.SC_S0 + 1]], sup = [S.sc[api.SC_SUP0], S.sc[api.SC_SUP0 + 1]];
        const proj = engine.projected(S);
        if (after.scores[0] !== sc[0] || after.scores[1] !== sc[1]) { bad("得点", [after.scores, sc]); break; }
        if (after.supply[0] !== sup[0] || after.supply[1] !== sup[1]) { bad("手持ち", [after.supply, sup]); break; }
        if (after.projected[0] !== proj[0] || after.projected[1] !== proj[1]) { bad("予測得点", [after.projected, proj]); break; }
        if ((after.phase === 2) !== (S.sc[api.SC_OVER] === 1)) { bad("終局", [after.phase, S.sc[api.SC_OVER]]); break; }
      }
      finals.push([g.info().scores, [S.sc[api.SC_S0], S.sc[api.SC_S0 + 1]]]);
      g.free();
    }
    return { tiles, games: seeds.length, moves, discards, meeplesPlaced, onlyTheirs, diffPositions, trusted, mismatches, finals };
  },
};

process.stdout.write(JSON.stringify(await commands[req.cmd](req)));
