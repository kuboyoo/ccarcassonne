// WASM（1スレッド）の終盤の読み切りの時間（docs/WASM.md「読み切りの時間」）。
//
//   node bench/wasm_solve.mjs <局面.txt> [--json 結果.json] [--wasm build/wasm] [--max-ms 1000] [--cap-ms 30000]
//
// 局面は1行1局面の snapshot の hex（Python の Game.snapshot().hex()、AWAIT_MOVE）。各局面で
//   (a) solve(maxMs=capMs, scoreDiff=false)             勝つ確率まで、期限は分布を測るための上限（0 は無制限）
//   (b) solve(maxMs=1000, scoreDiff=true)               ページの使い方（期待得点差の段が時間切れなら勝つ確率が最善の手）
//   (c) solve(moves=[m], maxMs=1000, scoreDiff=false)   最善でない合法手 m を1つ（行番号で決める）の勝つ確率
// を測り、山札の残り r ごとに分布を出す。--json には要約と局面ごとの結果（native との照合用）を書く。
import { readFileSync, writeFileSync } from "node:fs";
import { loadavg } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(name);
  return i < 0 ? def : args[i + 1];
};
const file = args[0];
const wasmDir = path.resolve(opt("--wasm", path.join(path.dirname(new URL(import.meta.url).pathname), "..", "build", "wasm")));
const maxMs = Number(opt("--max-ms", 1000));
const capMs = Number(opt("--cap-ms", 30000));
const jsonOut = opt("--json", null);

const { loadCcarcassonne } = await import(pathToFileURL(path.join(wasmDir, "ccarcassonne.mjs")));
const cc = await loadCcarcassonne();
const lines = readFileSync(file, "utf8").split("\n").map((s) => s.trim()).filter(Boolean);
const load0 = loadavg();
const t0 = Date.now();

// ms は実時間、cpu はこのプロセスの CPU 時間（機械が混んでいて CPU を取られた分を除いた目安。期限 maxMs は実時間で効く）。
function timed(g, o) {
  const c = process.cpuUsage(), s = performance.now();
  const r = cc.solve(g, o);
  const ms = performance.now() - s, u = process.cpuUsage(c);
  return { status: r.status, best: r.bestMove, win: r.winProb, diff: r.expectedScoreDiff, nodes: r.nodes, ms, cpu: (u.user + u.system) / 1000 };
}

const TIMEOUT = 3;
const rows = lines.map((hex, i) => {
  const g = cc.Game.fromSnapshot(Buffer.from(hex, "hex"));
  const r = g.info().remaining.reduce((a, b) => a + b, 0);
  const a = timed(g, { maxMs: capMs, scoreDiff: false });
  const b = timed(g, { maxMs, scoreDiff: true });
  const others = Array.from(g.legalMoves()).filter((m) => m !== a.best);
  const move = others.length ? others[(i * 7919) % others.length] : -1;
  const c = move < 0 ? null : { move, ...timed(g, { moves: [move], maxMs, scoreDiff: false }) };
  g.free();
  return { i, r, a, b, c };
});

const q = (xs, p) => {
  const s = [...xs].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.ceil((p / 100) * s.length) - 1)];
};
const dist = (xs) => ({ n: xs.length, p50: q(xs, 50), p90: q(xs, 90), p95: q(xs, 95), p99: q(xs, 99), max: Math.max(...xs) });
const summary = {};
for (const r of [...new Set(rows.map((x) => x.r))].sort((x, y) => x - y)) {
  const rs = rows.filter((x) => x.r === r);
  const cs = rs.filter((x) => x.c);
  summary[r] = {
    n: rs.length,
    a: {
      ms: dist(rs.map((x) => x.a.ms)), cpu: dist(rs.map((x) => x.a.cpu)), nodes: dist(rs.map((x) => x.a.nodes)),
      timeout: rs.filter((x) => x.a.status === TIMEOUT).length,
      within: rs.filter((x) => x.a.ms <= maxMs).length / rs.length, withinCpu: rs.filter((x) => x.a.cpu <= maxMs).length / rs.length,
    },
    b: {
      ms: dist(rs.map((x) => x.b.ms)),
      solved: rs.filter((x) => x.b.status !== TIMEOUT).length / rs.length,
      diffDone: rs.filter((x) => !Number.isNaN(x.b.diff)).length / rs.length,
    },
    c: { ms: dist(cs.map((x) => x.c.ms)), cpu: dist(cs.map((x) => x.c.cpu)), solved: cs.filter((x) => x.c.status !== TIMEOUT).length / cs.length },
  };
}
const load1 = loadavg();
const f = (x) => (x < 10 ? x.toFixed(2) : x.toFixed(0));
const d = (s) => `${f(s.p50)} / ${f(s.p90)} / ${f(s.p95)} / ${f(s.p99)} / ${f(s.max)}`;
console.log(`# ${file}  局面 ${rows.length}  node ${process.version}  max_ms ${maxMs}  cap_ms ${capMs}  ` +
  `負荷平均 ${load0.map((x) => x.toFixed(1)).join(" ")} → ${load1.map((x) => x.toFixed(1)).join(" ")}  ${((Date.now() - t0) / 1000).toFixed(0)} 秒`);
const pc = (x) => `${(100 * x).toFixed(1)}%`;
console.log("時間は ms の 中央値 / 90% / 95% / 99% / 最大");
for (const [r, s] of Object.entries(summary)) {
  console.log(`r=${r} 局面 ${s.n}  節点 ${d(s.a.nodes)}`);
  console.log(`  (a) 勝つ確率まで  実時間 ${d(s.a.ms)}（≤${maxMs}ms ${pc(s.a.within)}）  CPU ${d(s.a.cpu)}（≤${maxMs}ms ${pc(s.a.withinCpu)}）  上限で TIMEOUT ${s.a.timeout}`);
  console.log(`  (b) 期限つき・期待得点差も  実時間 ${d(s.b.ms)}  手が出た ${pc(s.b.solved)}  期待得点差まで ${pc(s.b.diffDone)}`);
  console.log(`  (c) 手1つ  実時間 ${d(s.c.ms)}  CPU ${d(s.c.cpu)}  期限内 ${pc(s.c.solved)}`);
}
if (jsonOut)
  writeFileSync(jsonOut, JSON.stringify({ file, node: process.version, maxMs, capMs, load: [load0, load1], summary, rows }));  // NaN は null
