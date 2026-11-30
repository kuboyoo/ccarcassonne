// WASM の速さ（docs/WASM.md「速さ」）: 境界を通した乱択の対局の手数/秒と、決まった評価器の探索の探索数/秒（1スレッド）。
// 使い方: node bench/bench_wasm.mjs [build/wasm] [simulations=800] [leaf_batch=8]
import path from "node:path";
import { pathToFileURL } from "node:url";

const dir = path.resolve(process.argv[2] || "build/wasm");
const sims = Number(process.argv[3] || 800), leafBatch = Number(process.argv[4] || 8);
const { loadCcarcassonne } = await import(pathToFileURL(path.join(dir, "ccarcassonne.mjs")));
const cc = await loadCcarcassonne();

let seed = 1;
const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);

// 乱択の対局（引きは drawRandom、手は legalMoves から一様、apply は検証つき）
{
  let moves = 0, games = 0;
  const t0 = performance.now();
  while (performance.now() - t0 < 3000) {
    const g = new cc.Game();
    while (g.drawRandom(random) >= 0) {
      const m = g.legalMoves();
      g.apply(m[Math.floor(random() * m.length)]);
      moves++;
    }
    g.free();
    games++;
  }
  const s = (performance.now() - t0) / 1000;
  console.log(`random playout: ${(moves / s).toFixed(0)} moves/s, ${(games / s).toFixed(1)} games/s`);
}

// 探索: 中盤（30手目）の局面、1 slot、決まった評価器（一様な事前確率、得点差から作る価値）
{
  const roots = [];
  for (let i = 0; i < 16; i++) {
    const g = new cc.Game();
    for (let k = 0; k < 30; k++) {
      g.drawRandom(random);
      const m = g.legalMoves();
      g.apply(m[Math.floor(random() * m.length)]);
    }
    g.drawRandom(random);
    roots.push(g);
  }
  const s = new cc.SearchSession({ leafBatch });
  let total = 0, collects = 0, maxCallMs = 0;
  const t0 = performance.now();
  for (let r = 0; performance.now() - t0 < 5000; r++) {
    s.setRoot(0, roots[r % roots.length], sims, { noise: true, seed: r });
    while (!s.allDone()) {
      const c0 = performance.now();
      const b = s.collect();
      const priors = new Float32Array(b.legalIds.length), values = new Float32Array(b.n);
      for (let i = 0; i < b.n; i++) {
        const lo = b.legalOffsets[i], hi = b.legalOffsets[i + 1];
        priors.fill(1 / (hi - lo), lo, hi);
        values[i] = Math.tanh((b.globals[i * 60 + 55] - b.globals[i * 60 + 56]) / 10);
      }
      s.apply(priors, values);
      maxCallMs = Math.max(maxCallMs, performance.now() - c0);
      collects++;
    }
    total += sims;
  }
  const sec = (performance.now() - t0) / 1000;
  console.log(`search (simulations=${sims}, leaf_batch=${leafBatch}): ${(total / sec).toFixed(0)} simulations/s, ` +
    `${(total / collects).toFixed(1)} simulations/collect, longest collect+apply ${maxCallMs.toFixed(1)} ms, ` +
    `heap ${(cc.module.HEAPU8.length / 1048576).toFixed(1)} MB`);
}
