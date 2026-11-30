// carcassonne-research の JS エンジン（web/carcassonne_engine.js）の表現との変換（docs/WASM.md「先方の JS エンジンとの対応」）。
// 先方の手 [cell, g, piece] ⇔ こちらの手 (cell << 6 | rot << 4 | slot)。種類・回転・断片の番号・座標は恒等で、
// 断片 piece ⇔ slot だけを表で引く。読み込み時に先方の表とこちらの表が一致することを確かめる。

// 先方の断片の種類（fast.build_tables の kmap）
const CITY = 0, ROAD = 1, FIELD = 2, MONASTERY = 3;

const lowestBit = (m) => 31 - Math.clz32(m & -m);

export class ResearchBridge {
  // cc: loadCcarcassonne() の戻り値、api: 先方のモジュール（Carcassonne）、engine: 先方の Engine。
  constructor(cc, api, engine) {
    this.cc = cc;
    this.api = api;
    this.engine = engine;
    this.check();
  }

  // 先方の表（種類の枚数・向きの数・断片）がこちらと同じかを確かめる。違えば例外。
  check() {
    const { cc, engine: e } = this;
    const P = e.P;
    if (e.nvar.length !== 24) throw new Error("先方の種類の数が24でない");
    for (let ti = 0; ti < 24; ti++) {
      if (e.counts[ti] !== cc.typeCount(ti)) throw new Error(`種類 ${ti} の枚数が違う`);
      if (e.nvar[ti] !== cc.numRot(ti)) throw new Error(`種類 ${ti} の向きの数が違う`);
      for (let vi = 0; vi < e.nvar[ti]; vi++) {
        const g = e.vbase[ti] + vi;
        for (let pi = 0; pi < P; pi++) {
          const mine = cc.slotOfPiece(ti, vi, pi);
          if (pi >= e.npc[g]) {
            if (mine !== -1) throw new Error(`種類 ${ti} 向き ${vi} の断片の数が違う`);
            continue;
          }
          const k = e.pkind[g * P + pi];
          const theirs = k === CITY || k === ROAD ? 1 + lowestBit(e.psides[g * P + pi])
            : k === FIELD ? 5 + lowestBit(e.phalves[g * P + pi]) : k === MONASTERY ? 13 : -1;
          if (mine !== theirs || cc.pieceOfSlot(ti, vi, mine) !== pi)
            throw new Error(`種類 ${ti} 向き ${vi} 断片 ${pi} の slot が違う（${theirs} と ${mine}）`);
        }
      }
    }
  }

  // 先方の手 [cell, g, piece（-1 はなし）] → こちらの手
  toMove([cell, g, piece]) {
    const [x, y] = this.api.xyOf(cell);
    const ti = this.engine.gTi[g], rot = this.engine.gVi[g];
    return this.cc.packMove(x, y, rot, piece < 0 ? 0 : this.cc.slotOfPiece(ti, rot, piece));
  }

  // こちらの手（type は置くタイルの種類）→ 先方の手
  fromMove(move, type) {
    const [x, y, rot, slot] = this.cc.unpackMove(move);
    return [this.api.cellOf(x, y), this.engine.vbase[type] + rot, slot === 0 ? -1 : this.cc.pieceOfSlot(type, rot, slot)];
  }

  // 先方の局面 S の山札から、位置 drawIndex（前に見た S.sc[SC_DRAW]）以降に取られた種類の列（捨てた種類、最後が引いた種類）。
  // こちらの Game.draw へ順に渡せば同じ局面になる（終局で残りを捨てた分は、こちらは apply の終局処理が行う）。
  drawsSince(S, drawIndex) {
    return Array.from(S.deck.subarray(drawIndex, S.sc[this.api.SC_DRAW]));
  }
}
