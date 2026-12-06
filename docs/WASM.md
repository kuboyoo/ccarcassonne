# WebAssembly（ブラウザ用のビルド）

静的なウェブページ（Web Worker、サーバーなし、GitHub Pages）で AI を動かすためのビルド。網の推論は呼び出し側
（ONNX Runtime Web）が行い、局面の管理・観測の符号化・木探索・網の出力の後処理・終盤の読み切りをこのエンジンの WASM が行う。
境界は Python の binding（`src/bindings.cpp`）と同じ意味で切り、結果はビット一致させる（下の「テスト」）。

## ビルド

```bash
source ~/emsdk/emsdk_env.sh                       # emsdk（リポジトリの外）
emcmake cmake -S . -B build/wasm && cmake --build build/wasm -j
```

- 成果物（`build/wasm/`、コミットしない）: `ccarcassonne_core.mjs`（MODULARIZE した ES モジュール）・`ccarcassonne_core.wasm`・
  包みの `ccarcassonne.mjs`・先方の JS エンジンとの変換 `research.mjs`（後の2つは `wasm/` の写し）。ページへはこの4つを置く。
- 大きさ（2026-12-06）: `ccarcassonne_core.wasm` 155,127 バイト、`ccarcassonne_core.mjs` 10,165 バイト。
- 対象は Emscripten の toolchain で `emcmake cmake` したときだけ作る（`CMakeLists.txt` の `if(EMSCRIPTEN)`）。通常のビルド・
  Python の拡張には影響しない。
- `-O3`、pthread なし（SharedArrayBuffer が使えない前提）、`ALLOW_MEMORY_GROWTH`、`FILESYSTEM=0`、`ENVIRONMENT=web,worker,node`。
- 例外は `-fwasm-exceptions`（WebAssembly の例外処理）で有効にする。読み切りの期限（`max_ms`・`max_nodes`）は `solver.h` が
  `throw Stop{}` で深い再帰を抜けて受け止める作りで、例外を無効にすると期限に届いたところで abort するため。
  `-fwasm-exceptions` は Chrome 95・Firefox 100・Safari 15.2・Node 17 以降で動く。例外を投げない経路の速さは変わらない。
- 1スレッド: 探索の `SearchConfig.threads` と読み切りの `threads` は境界の中で 1 に固定する（`std::thread` を作らない）。
- 入れた環境（2026-11-30）: emsdk を `~/emsdk`（`git clone https://github.com/emscripten-core/emsdk` → `./emsdk install latest`・
  `./emsdk activate latest`）、emcc 7.0.1。node は手元の v22.23.4（nvm）。node が無ければ emsdk 付属の node を使う。

## C の境界（`wasm/ccarcassonne_wasm.cpp`、`extern "C"`）

整数・実数・ポインタ（WASM のメモリの番地）だけを受け渡す。手は packed 整数（`docs/DESIGN.md` §2）。
**メモリの持ち主**: `*_new`・`*_copy` が返した物は呼び出し側が `*_free` で消す。出力の領域（下の「出力の領域」）は境界が
持ち、次に同じ物を呼ぶまで有効（JS は型付き配列の view で読み、保つなら写す）。メモリが伸びると古い view は使えなくなるので、
包みは呼ぶたびに view を作り直す。失敗は負の値（ポインタは 0）で返し、理由を `cc_last_error()`（UTF-8 の文字列）に残す。

### 共通

| 関数 | 内容 |
|---|---|
| `const char* cc_last_error()` | 直前の失敗の理由 |
| `const char* cc_fingerprint()`・`int cc_observation_version()` | 観測の fingerprint（16進16桁）と版。Python の `OBSERVATION_FINGERPRINT`・`OBSERVATION_VERSION` と同じ |
| `int cc_rules_version()` | 規則の版（`docs/RULES.md`「勝敗」。Python の `RULES_VERSION` と同じ） |
| `int cc_num_rot(type)`・`int cc_type_count(type)` | 種類の回転の数（1・2・4）と枚数 |
| `int cc_slot_of_piece(type, rot, piece)`・`int cc_piece_of_slot(type, rot, slot)` | 断片の番号と slot の対応（`SLOT`・`SLOT_PIECE`。無効は −1） |

### 対局（`State*`）

| 関数 | 内容 |
|---|---|
| `State* cc_game_new(sym)`・`State* cc_game_copy(g)`・`void cc_game_free(g)` | 新しい対局（開始タイルを置いた AWAIT_DRAW。`sym` は `Game(sym)` と同じ）・複製・破棄 |
| `State* cc_game_from_snapshot(p, len)`・`int cc_state_size()` | 局面の復元（下の「局面の受け渡し」）。len が `cc_state_size()` と違えば 0。g の番地から `cc_state_size()` バイトが局面そのもの（Python の `snapshot()` と同じバイト列） |
| `int cc_game_draw(g, type)` | 引いた種類を渡す。置ければ引いて 1（AWAIT_MOVE）、置けなければ捨てて 0（AWAIT_DRAW のまま）。残っていない・引く局面でない・範囲外は −1 |
| `int cc_game_legal(g)` | 合法手の数。手は `cc_out_u32()` に `gen_moves` の順（＝ Python の `legal_moves()`）。AWAIT_MOVE でなければ 0 |
| `int cc_game_apply(g, move)` | 検証つきの着手（Python の `apply`）。0、不正なら −1 |
| `void cc_game_apply_trusted(g, move)` | 検証なしの着手（Python の `apply_trusted`）。先方の履歴の再生用（下の「先方の履歴の再生」）。不正な手を渡した結果は未定義 |
| `const int32_t* cc_game_info(g)` | 34要素: phase・player・cur_type・score[2]・supply[2]・projected[2]・n_tiles・remaining[24]。終局後の score が最終得点（projected も同じ） |
| `int cc_game_winner(g)` | 勝者 0・1（`winner`。同点は後手の 1）。終局でなければ −1 |
| `int cc_game_tiles(g)` | 置いたタイルの数 n。`cc_out_i32()` に [n,4] の x・y・type・rot（置いた順。Python の `tiles()`） |
| `int cc_game_meeples(g)` | 盤上のミープルの数 n。`cc_out_i32()` に [n,4] の player・x・y・slot（Python の `meeples()`） |

`cc_out_u32()`・`cc_out_i32()` は境界が持つ出力の領域（次に `cc_game_*` を呼ぶまで有効）。
`malloc`・`free` も出す（JS が入力のバイト列・手の列を WASM のメモリへ置くため）。

**局面の受け渡し（スナップショット）**: Python の `Game.snapshot()` は `State` のバイト列そのもの（3,722 バイト）。`State` は
`uint8_t`・`uint16_t`・`int16_t` とその配列だけで、native（x86-64）も WASM（wasm32）も little-endian・同じ整列（2バイト）なので、
大きさ・各欄の位置・詰め物は同じになり、そのまま写せる（中身は確かめない。Python の `from_snapshot` と同じ）。テストで、
Python の snapshot を WASM で復元した局面の info・合法手・観測が一致し、WASM から取り出したバイト列が元と同じことを確かめる。

### 観測と網の入出力（`Batch*`）

束は網（ONNX）の入力をそのまま渡せる形で WASM のメモリに置く。n は局面（葉）の数、t は束の中の最大トークン数を
`token_multiple`（既定 32）の倍数へ切り上げた数で、Python の `collect` の T と同じ。

| 領域 | 型・形 | 内容 |
|---|---|---|
| tokens | float32 [n,t,88] | `encode` の uint8 の tokens をそのまま実数にしたもの（尺度は網の側） |
| coords | int32 [n,t,2] | `encode` の int8 の coords |
| n_tokens | int32 [n] | |
| globals | float32 [n,60] | `encode` の uint8 の globals |
| legal_ids | int32 [legal_offsets[n]] | 方策の添字（トークン番号 × 56 + rot × 14 + slot。sym をかけた後）。並びは各局面の `gen_moves` の順 |
| legal_offsets | int32 [n+1] | 局面ごとの合法手の範囲（置いた直後の葉は空） |
| phase・sym | uint8 [n] | 葉の phase（AWAIT_DRAW = 価値だけ、AWAIT_MOVE = 方策と価値）と sym |
| policy | float32 [n,t,56] | **呼び出し側が書く**: 網の方策の生の出力（logit） |
| value | float32 [n] | **呼び出し側が書く**: 網の価値の生の出力（logit） |
| priors・values | float32 [legal_offsets[n]]・[n] | 後処理の結果（下）。低水準の apply では呼び出し側が書く |

`features`・`n_frontier` は網が使わないので出さない。

| 関数 | 内容 |
|---|---|
| `Batch* cc_batch_new()`・`void cc_batch_free(b)` | 単一の局面の符号化用の束（探索のセッションは自分の束を持つ） |
| `int cc_encode(b, g, sym, multiple)` | 局面 g（終局でない）を sym で符号化して n = 1 の束にする。t を返す（`encode([g], [sym], T=t)` と同じ値） |
| `const int32_t* cc_batch_layout(b)` | 14要素: n・t・tokens・coords・n_tokens・globals・legal_ids・legal_offsets・phase・sym・policy・value・priors・values の番地 |
| `int cc_batch_postprocess(b)` | policy・value の logit から priors・values を作る（下） |

**後処理**（学習側 `dlcarcassonne/network/legal.py` の `legal_log_softmax` と `inference/evaluator.py` と同じ式）:
葉ごとに、合法手の logit を `legal_ids` で引き（policy を [n, t·56] と見た行の中の添字）、最大値 m を引いた
`s = l − m`、`z = Σ exp(s)`（並びの順に足す）、`prior = exp(s − log z)`。価値は `2·sigmoid(v) − 1 = 2 / (1 + exp(−v)) − 1`。
`legal_ids` は sym をかけた後の添字で、並びは辺（`gen_moves` の順）と同じなので、対称の戻しは要らない（Python の経路と同じ。
priors はそのまま辺へ対応する）。

精度: **float64 で求めて float32 へ1回だけ丸める**。学習側の torch は float32 で求めるが、float32 の exp・log は実装ごとに
1 ulp ほど違い（WASM の musl・numpy・torch の SIMD 版）、log z の 1 ulp が priors では十数 ulp になるので、float32 の式では
どの2つの実装もビット一致しない（実測: 同じ float32 の式で WASM と numpy の priors が最大 16 ulp・4割の値でずれた）。
float64 なら丸めた結果は実装に依らずほぼ常に同じになり、Python の側で同じ計算（numpy の float64）をすれば探索の結果まで
ビット一致する（テスト）。学習側の torch（2.10、CPU、float32）との差は priors で最大 26 ulp（相対 1.8e−6、平均 3 ulp）、
価値で絶対値 1.2e−7 以下（乱数の logit 200行・合法手 1〜120 で実測）で、torch 自身の float32 の誤差の大きさと同じ。

### 探索（`Session*`。`docs/SEARCH.md` §3 と同じ流れ）

| 関数 | 内容 |
|---|---|
| `Session* cc_session_new(slots, leaf_batch, c_puct, fpu_reduction, vl_penalty, pw_c, pw_alpha, dirichlet_total_alpha, dirichlet_epsilon, sym_mode, token_multiple, root_expand_all)` | `SearchConfig` の全項目（threads は 1 に固定）。sym_mode は 0 none・1 search・2 leaf。不正なら 0 |
| `void cc_session_free(s)`・`Batch* cc_session_batch(s)` | 破棄・セッションの束 |
| `int cc_session_set_root(s, slot, g, simulations, noise, seed_lo, seed_hi)` | seed は 64bit を下位・上位の32bit で |
| `int cc_session_all_done(s)` | |
| `int cc_session_collect(s)` | 葉を集めて束に書き、葉の数 n を返す（n = 0 もある。そのときも apply を呼ぶ） |
| `int cc_session_apply_logits(s)` | 束の policy・value（logit）を後処理して apply する。この apply で探索を終えた slot の数を返し、slot は `cc_session_finished(s)`（int32） |
| `int cc_session_apply(s)` | 低水準: 束の priors・values を呼び出し側が書いて apply する（Python の `apply(priors, values)`。検証も同じ） |
| `int cc_session_root(s, slot)` | 根の合法手の数 n（探索の途中でも呼べる。進み具合の表示用）。`cc_session_root_layout(s)` の番地に moves（uint32）・visits（int32）・q（float32）・priors（float32）、各 n 個 |
| `float cc_session_root_value(s, slot)`・`float cc_session_root_raw_value(s, slot)`・`int cc_session_simulations(s, slot)` | Python の同名 |
| `int cc_session_best_move(s, slot)` | 最多訪問の手、同数なら Q が最大、それも同じなら `gen_moves` の順で先（根を評価する前は −1） |

collect の後は apply まで collect・set_root を受けない（−1）。

1手の探索は JS が collect / apply を1回ずつ呼んで回す（1回の呼び出しは葉の束1つ分だけ進むので長くブロックしない。実測は
下の「速さ」）。合間に `cc_session_root`・`cc_session_simulations` で済んだ探索数・根の手ごとの訪問数と Q を読める。
時間で打ち切るときは、そこで回すのをやめて根の統計を読む（Python と同じ）。

メモリ: 木は slot ごとに節点と辺（各24バイト）で、1探索あたり約 2 KB（native の `bench_search` で 800探索 1.6 MB/slot、
3200探索・葉の束32 で 6.4 MB/slot。合法手の数で変わる）。`ALLOW_MEMORY_GROWTH` でヒープは必要なだけ伸びる。
3200探索・葉の束32 の1 slot でヒープは初期の 16 MB のまま（実測）。

### 読み切り（`docs/SOLVER.md`）

| 関数 | 内容 |
|---|---|
| `int cc_solve(g, max_ms, max_nodes, exact, score_diff, moves, n_moves)` | 1スレッドで読む。moves（uint32 の番地）・n_moves は根で読む手（Python の `moves`。n_moves = 0 は全合法手。合法で重複なし）。状態（`PROVEN_WIN` 0・`PROVEN_LOSS` 1・`SOLVED` 2・`TIMEOUT` 3・`UNPROVEN` 4）か −1 |
| `const double* cc_solve_result()` | 5要素: best_move（無しは −1）・win_prob・expected_score_diff（無しは NaN）・nodes・elapsed_ms |

期限（`max_ms`）は `std::chrono::steady_clock`（Emscripten では `performance.now()`。node ではマイクロ秒より細かい。ブラウザは
対策で 0.1 ms 程度に粗くすることがあるが、1 秒の期限には十分）を 1,024 節点ごとに見る（pthread なしでも同じ。1,024 節点は
WASM で 1 ms 未満）。期限の振る舞いは native と同じ（`docs/SOLVER.md`「手順」6）:

- 勝つ確率の段（手順 2・3）の途中で期限が来たら TIMEOUT（best_move −1・win_prob NaN）。
- 期待得点差の段（手順 4）の途中で期限が来たら、手順 2・3 の結果（状態・best_move・win_prob）を返し、expected_score_diff だけ NaN。
  したがって `cc.solve(g, {maxMs: 1000, scoreDiff: true})` を1回呼べば、1 秒で勝つ確率まで済めば「勝つ確率が最善の手」が必ず返り、
  期待得点差まで済めばその中で期待得点差が最大の手になる。

## JS の包み（`wasm/ccarcassonne.mjs`）

型付き配列と素の値で呼ぶだけの薄い層。網の推論やページの部品は入れない。

```js
import { loadCcarcassonne } from "./ccarcassonne.mjs";
const cc = await loadCcarcassonne();          // ccarcassonne_core.mjs / .wasm を読む
const g = new cc.Game();                      // g.free() で消す
const h = cc.Game.fromSnapshot(bytes);        // Python の Game.snapshot() のバイト列（Uint8Array）から。大きさが違えば例外
g.snapshot();                                 // Uint8Array（写し。Python の Game.from_snapshot に渡せる）
g.draw(type);                                 // true: 引いた、false: 置けないので捨てた
g.drawRandom(Math.random);                    // 山札の残りから一様に引き、置けなければ捨てて繰り返す（自前で山札を持たないとき）
g.legalMoves();                               // Uint32Array（写し）
g.apply(move);  g.info();                     // {phase, player, curType, scores, supply, projected, nTiles, remaining}
g.applyTrusted(move);                         // 検証なし（先方の履歴の再生だけに使う。下の「先方の履歴の再生」）
g.tiles(); g.meeples();                       // Int32Array [n*4]（写し）
g.winner();                                   // 終局の勝者 0・1（同点は後手の 1。終局でなければ例外）。cc.rulesVersion は規則の版

const obs = new cc.Observer();                // 探索なしで網だけで指す用
const b = obs.encode(g, sym, 32);             // {n, t, tokens, coords, nTokens, globals, legalIds, legalOffsets, ...}（view）
const { priors, values } = obs.postprocess(policy, value);   // 網の出力（Float32Array）→ 合法手の priors（gen_moves の順）と価値

const s = new cc.SearchSession({ slots: 1, leafBatch: 8, cPuct: 0.25, fpuReduction: 0.2, ... });
s.setRoot(0, g, 200, { noise: false, seed: 1 });
while (!s.allDone()) {
  const b = s.collect();                      // b.n === 0 なら網を呼ばずに applyLogits へ
  const [policy, value] = await 網(b);        // tokens [n,t,88]・coords [n,t,2]・nTokens [n]・globals [n,60]
  s.applyLogits(policy, value);               // または s.apply(priors, values)（低水準）
}
const r = s.root(0);                          // {moves, visits, q, priors, value, rawValue, simulations, bestMove}
cc.solve(g, { maxMs: 1000, maxNodes: 0, exact: true, scoreDiff: true });   // {status, bestMove, winProb, expectedScoreDiff, nodes, elapsedMs}
cc.solve(g, { moves: [m], scoreDiff: false, maxMs: 1000 });                  // 指した手 m の厳密な勝つ確率（Python の moves）
```

`collect`・`encode` が返す view は次にエンジンを呼ぶまで有効。設定の名前は `SearchConfig` の項目の camelCase（`slots`・
`leafBatch`・`cPuct`・`fpuReduction`・`vlPenalty`・`pwC`・`pwAlpha`・`dirichletTotalAlpha`・`dirichletEpsilon`・`symMode`
（"none"・"search"・"leaf"）・`tokenMultiple`・`rootExpandAll`）で、省いた項目は Python と同じ既定値。

## 先方の JS エンジンとの対応（`wasm/research.mjs`）

先方（carcassonne-research の `web/carcassonne_engine.js`。Python の `src/carcassonne/fast.py` を移したもの）の表現:
手は `[cell, g, piece]`（`cell = (x + 72)·145 + (y + 72)`、`g = vbase[ti] + vi` は種類 ti の向き vi の通し番号、`piece` は
その向きの断片の番号で −1 はミープルなし）。引いたタイルは `S.sc[SC_CUR]`（種類 ti）、山札は `S.deck` と `S.sc[SC_DRAW]`。

| 先方 | こちら | 根拠 |
|---|---|---|
| 種類 ti（`PLAY_DATA.tiles[ti].id`） | 種類 type（`data/tiles.json` の並び） | 恒等。24種とも id・枚数・向きの数が一致（下の表。`research.mjs` が読み込み時に確かめる） |
| 向き vi | rot | 恒等（先方の Variant の番号＝時計回りの回転数。基準の棋譜の差分テスト `docs/DESIGN.md` §6-3 と同じ） |
| 座標 (x, y) | (x, y) | 恒等（x が東、y が北。先方の `DIRCELL = [+1, +G, −1, −G]` は N=(0,+1)・E=(+1,0)） |
| 断片 piece | slot = `SLOT[type][rot][piece]` | 断片の並びは同じ規則（`docs/DESIGN.md` §3）。逆は `SLOT_PIECE`。−1 ↔ 0 |
| 描画 `TileArt.paint(g, S, PLAY_DATA.tiles[ti].variants[vi])` | (type, rot) | 恒等。ミープルの位置は断片 piece（＝ `cc_piece_of_slot`） |

`research.mjs` の `ResearchBridge(cc, api, engine)` は、読み込み時に先方の表（`nvar`・`counts`・`pkind`・`psides`・`phalves`）から
断片ごとの slot を「都市・道は 1 + 最小の辺、草原は 5 + 最小の半辺、修道院は 13」で作り、こちらの表と全部一致することを確かめる
（違えば例外）。`toMove([cell, g, piece])`・`fromMove(move, type)`・`drawsSince(S, drawIndex)`（先方の山札から取られた種類の列。
捨てた種類、最後が引いた種類）を持つ。

### 先方の履歴の再生

先方の JS エンジン（対局ページ）は、ミープルを置ける条件を「断片が直接接する隣の地物」だけで見るため、規則では置けない手
（同じタイルの別の草原の断片を経由して占有された草原とつながる草原へ置く手。`docs/RULES.md`「占有の判定」）を人に許す。
こちらの `apply`（検証つき）はその手を不正として拒むので、**先方の履歴（対局ページの棋譜など）を再生するときは
`applyTrusted` を使う**。着手の意味（配置 → ミープル → 得点）は先方と同じなので、再生した局面・得点は先方と一致する。
`applyTrusted` に渡してよいのは、その局面で先方が合法とした手だけ（配置は合法で、断片の番号が範囲内）。AI の手や人の入力を
こちらの規則で確かめるときは `apply`・`legalMoves` を使う。

| type | 記号 | id | 枚数 | 向きの数 |
|---|---|---|---|---|
| 0 | V | bent_road | 9 | 4 |
| 1 | B | chapel | 4 | 1 |
| 2 | A | chapel_with_road | 2 | 4 |
| 3 | R | city_bottom_grass | 3 | 4 |
| 4 | Q | city_bottom_grass_shield | 1 | 4 |
| 5 | T | city_bottom_road | 1 | 4 |
| 6 | S | city_bottom_road_shield | 2 | 4 |
| 7 | P | city_diagonal_top_left_road | 3 | 4 |
| 8 | O | city_diagonal_top_left_shield_road | 2 | 4 |
| 9 | N | city_diagonal_top_right | 3 | 4 |
| 10 | M | city_diagonal_top_right_shield | 2 | 4 |
| 11 | H | city_left_right | 3 | 2 |
| 12 | G | city_narrow | 1 | 2 |
| 13 | F | city_narrow_shield | 2 | 2 |
| 14 | E | city_top | 5 | 4 |
| 15 | L | city_top_crossroads | 3 | 4 |
| 16 | I | city_top_right | 2 | 4 |
| 17 | K | city_top_road_bend_left | 3 | 4 |
| 18 | J | city_top_road_bend_right | 3 | 4 |
| 19 | D | city_top_straight_road | 4 | 4 |
| 20 | X | crossroads | 1 | 1 |
| 21 | C | full_city_with_shield | 1 | 1 |
| 22 | U | straight_road | 8 | 2 |
| 23 | W | three_split_road | 4 | 4 |

（この表は `data/tiles.json` と先方の `docs/play_data.js` の `tiles` を並べたもの。`tests/test_wasm.py` が両者の一致を確かめる。）

## テスト

`.venv/bin/python -m pytest -q tests/test_wasm.py`（`build/wasm/` が無いか node が無ければ skip。通常の `pytest -q` にも含まれる）。
node の側は `tests/wasm/driver.mjs`（JSON を受けて JSON を返す）。

- native とビット一致: 乱択の300局（Python の `Rng` で引きと手を決め、同じ手順を WASM で再生）の毎手で、合法手の列・
  `cc_game_info`（得点・手持ち・予測得点・残り）・置いたタイルとミープル・観測の全配列（AWAIT_MOVE と AWAIT_DRAW の両方、
  sym は手ごとに変える。tokens・coords・n_tokens・globals・legal_ids・legal_offsets）が Python の binding と一致（観測は
  バイト列のハッシュで比べる）。fingerprint・規則の版、終局の勝者（`winner`）も一致。
- 探索: 決まった評価器（一様な事前確率と、価値 = clamp((globals[55] − globals[56]) / 32, −1, 1)。float32 で JS と Python が
  同じ値になる）で、いくつかの局面・設定（雑音・根の全展開・sym_mode の3つ・葉の束 1・8・16・32・負の fpu・全項目を既定から変えた設定・2 slot、200〜800探索）の根の統計
  （手・訪問数・Q・事前確率・根の値・探索数・最善手）が Python の `SearchSession` とビット一致。
- 後処理: 決まった「網」（tokens から整数演算で作る logit。float32 で厳密）の出力を `applyLogits` に渡した探索が、同じ logit を
  Python（numpy の float64 で同じ式、float32 へ丸める）で後処理して `apply` に渡した探索と、上と同じ全設定でビット一致。
  単一局面の `encode`＋`postprocess` の priors・価値も numpy（float64）とビット一致し、float32 で計算した値との差が 32 ulp 以内。
- 進み具合とメモリ: 3200探索・葉の束32 を collect/apply 1回ずつ回し、毎回の根の統計で済んだ探索数 = 訪問数の合計が増えていき、
  ヒープが 256 MB 未満。
- 読み切り: 終盤（山札 0〜3枚）の局面で Python の `solve(threads=1)` と status・best_move・win_prob・expected_score_diff が一致
  （根の手を限る `moves` も。不正な手・重複は失敗）。節点数の上限で期待得点差の段の途中で止めると、状態・best_move・win_prob は勝つ確率だけの読み切りと
  同じで expected_score_diff が NaN。時間の期限: `maxMs = 1` の重い局面で TIMEOUT がすぐ返り、勝つ確率の段だけ済む長さにすると
  best_move・win_prob が返り expected_score_diff が NaN。
- スナップショット: 乱択の対局のいろいろな点（AWAIT_DRAW・AWAIT_MOVE・OVER）の Python の snapshot を WASM で復元し、info・タイル・
  ミープル・合法手・観測が Python と一致し、WASM の snapshot が元のバイト列と同じ。大きさの違うバイト列は失敗。
- 先方の JS エンジンとの一致: node で先方の `web/carcassonne_engine.js` と `docs/play_data.js` を読み（読むだけ）、先方の山札で
  乱択の300局を両方で進め（先方の乱択の手は、こちらでも合法なら `apply`、先方だけが合法なら `applyTrusted` で適用）、毎手の得点・手持ち・予測得点、終局の最終得点が一致
  （carcassonne-research が無ければ skip）。合法手の集合（変換後）の差は「先方だけが合法」の手に限り、どれも先方のエンジンで
  タイルだけ置いた（`placeTile`）後にその断片の地物にミープルがいる手（`docs/RULES.md`「占有の判定」）。差の数も記録する
  （2026-12-06: 300局の 21,292 局面のうち 43 局面で計45手。先方の乱択がその手を選んだことはなく、`applyTrusted` は下の場面で確かめる）。
- `applyTrusted`: `docs/RULES.md`「占有の判定」の例の手を、`apply` は拒み、`applyTrusted` は Python の `apply_trusted` と同じ局面にする。

## 速さ（node、1スレッド）

`node bench/bench_wasm.mjs`（乱択の対局の手数/秒と、決まった評価器の探索の探索数/秒）。native は `build/bench_playout`・
`build/bench_search`。

2026-11-30、同じ機械（24コア、負荷平均 3〜4）。native は `-march=native` の `-O3`。WASM の乱択は境界を通す（JS で引き・
`legalMoves` の写し・検証つきの `apply`）、native は `draw_random`・`random_move`・`apply` を直接。探索は 1 slot・中盤の局面・
決まった評価器（JS で書いた一様な事前確率と tanh の価値。native は `tests/native/fixed_evaluator.h`）。

| 項目 | WASM（node 22） | native（`bench_playout`・`bench_search 1 …  1`） | 比 |
|---|---|---|---|
| 乱択の対局 | 52〜53万手/秒（7,300〜7,500局/秒） | 250万手/秒（3.5万局/秒） | 0.21 |
| 探索（800探索、葉の束8） | 9.7万探索/秒 | 16.4〜16.9万探索/秒 | 0.58 |
| 探索（3200探索、葉の束32） | 9.6万探索/秒 | 20.3万探索/秒 | 0.47 |

探索の1回の collect＋apply（評価器を含む）は最長 1.0 ms（葉の束8）・1.5 ms（葉の束32）。網つきでは網の推論が支配的になる。

## 読み切りの時間（node、1スレッド）

対戦ページの「おすすめの手」を、山札の残り r（手持ちを除く）≤ 3 の局面で `cc.solve(game, {maxMs: 1000, scoreDiff: true})` の
1回で出す計画のための計測。採用の条件は「95% 以上が 1 秒以内に読み切れる」「読み切れた局面で返す手の真の勝つ確率が最善と同じ」。

```bash
.venv/bin/python bench/solver_endgame.py positions --r 3 --n 2000 --out r3.txt        # 貪欲法の局面（学習側の局面ならこの手順は不要）
node bench/wasm_solve.mjs r3.txt --json r3.json                                     # 1行1局面の snapshot の hex
.venv/bin/python bench/solver_endgame.py wasm-check --positions r3.txt --json r3.json  # native の solve と照合
```

`bench/wasm_solve.mjs` は各局面で (a) `solve({maxMs: 30000, scoreDiff: false})`（勝つ確率まで。30 秒は分布を測るための上限）、
(b) `solve({maxMs: 1000, scoreDiff: true})`（ページの使い方）、(c) `solve({moves: [m], maxMs: 1000, scoreDiff: false})`（最善でない
合法手 m を1つ。ページで「人が指した手の厳密な勝つ確率」を出す呼び出し）を測り、r ごとに実時間（`performance.now()`）と
プロセスの CPU 時間（`process.cpuUsage()`。機械が混んでいて CPU を取られた分を除いた目安）の分布を出す。
`wasm-check` は (a)・(b)・(c) の結果を native の `solve`（1スレッド）と照合する（(a) と (c): status・best_move・win_prob、
(b) で期待得点差まで済んだ局面: 4つとも、(b) で期待得点差の段が時間切れの局面: 勝つ確率だけの読み切りと同じ status・best_move・
win_prob で、その手の native の真の勝つ確率（`moves=[その手]`）が最善と同じ）。

### 結果（2026-12-04、node v22.23.4、各計測を `taskset` で別々の CPU に固定）

局面は2種類。**学習側**: dlcarcassonne の自己対戦の局面（`models/endgame/wasm/r{1,2,3}.txt`。全部 AWAIT_MOVE・合法手 2 以上）。
**貪欲法**: 公式の貪欲法（meeple_cost 2.5、ε 0.05）どうしの対局の局面（`solver_endgame.py positions`、seed 3、1局に1つ）。
**測ったのは node** で、ブラウザ（同じ V8 の Chrome なら同程度のはず）では測っていない。機械は他の仕事で混んでいた
（負荷平均 25.7（24 コア）で始まり、r = 3 の途中で他の仕事が終わって 4.5 で終わった）。r ≤ 2 と貪欲法の r = 3 の前半は混んだ中で
測ったので実時間は CPU 時間より長い（学習側の r = 3 は実時間と CPU 時間がほぼ同じ）。

時間は ms の 中央値 / 90% / 95% / 99% / 最大（実時間）。

| 局面 | r | 数 | (a) 勝つ確率まで | (a) ≤ 1 秒 | (b) 手が出た | (b) 期待得点差まで | (c) 手1つ | (c) ≤ 1 秒 |
|---|---|---|---|---|---|---|---|---|
| 学習側 | 1 | 500 | 0.12 / 0.58 / 0.85 / 3.9 / 14 | 100% | 100% | 100% | 0.01 / 0.05 / 0.10 / 0.19 / 1.8 | 100% |
| 学習側 | 2 | 2,000 | 1.8 / 44 / 68 / 139 / 722 | 100% | 100% | 99.8% | 0.22 / 0.76 / 1.0 / 3.8 / 20 | 100% |
| 学習側 | 3 | 2,000 | 40 / 332 / 679 / 4,252 / 19,124 | **96.5%** | 96.5% | 36.3% | 1.7 / 54 / 95 / 220 / 935 | 100% |
| 貪欲法 | 1 | 2,000 | 0.11 / 0.31 / 0.55 / 2.7 / 15 | 100% | 100% | 100% | 0.01 / 0.05 / 0.09 / 0.18 / 2.0 | 100% |
| 貪欲法 | 2 | 2,000 | 0.85 / 37 / 67 / 160 / 479 | 100% | 100% | 99.9% | 0.19 / 0.58 / 0.86 / 3.7 / 11 | 100% |
| 貪欲法 | 3 | 2,000 | 26 / 226 / 433 / 2,895 / 30,002 | 97.5%（CPU 98.3%） | 97.4% | 46.7% | 2.2 / 47 / 85 / 285 / 721 | 100% |

- (b) で手が出なかった（勝つ確率の段が 1 秒で済まなかった）局面は、(a) が 1 秒を超えた局面とほぼ同じ。期待得点差の段は r = 3 では
  半分以上が 1 秒で済まないが、そのときも勝つ確率が最善の手が返る（下の照合）。
- 1 秒を超える局面は r = 3 の SOLVED（必勝でも必敗でもない、手順 3 の厳密値が要る局面。学習側 365/2,000）に集まる
  （学習側で 1 秒超 69 のうち 68、合法手の中央値 119（全体は 56））。必勝・必敗の局面は 95%点が 0.2〜0.3 秒。
- native との照合: 6 つの局面の集合の全局面で、(a)・(b)・(c) の食い違い 0（学習側 r = 3 は (a) 2,000・(b) 期待得点差まで 725・
  (b) 期待得点差の段が時間切れ 1,206・(c) 2,000。貪欲法の r = 3 は (a) 1,999（上限 30 秒で TIMEOUT 1）・(b) 期待得点差まで 934・
  (b) 期待得点差の段が時間切れ 1,014・(c) 1,998。数は下の生の出力）。

生の出力（学習側 r = 3 の `node bench/wasm_solve.mjs` と `wasm-check`）:

```
# dlcarcassonne/models/endgame/wasm/r3.txt  局面 2000  node v22.23.4  max_ms 1000  cap_ms 30000  負荷平均 25.7 30.7 26.9 → 4.5 8.0 18.4  2063 秒
時間は ms の 中央値 / 90% / 95% / 99% / 最大
r=3 局面 2000  節点 43297 / 361820 / 673535 / 3870911 / 26724767
  (a) 勝つ確率まで  実時間 40 / 332 / 679 / 4252 / 19124（≤1000ms 96.5%）  CPU 40 / 331 / 678 / 4237 / 19025（≤1000ms 96.5%）  上限で TIMEOUT 0
  (b) 期限つき・期待得点差も  実時間 1000 / 1001 / 1001 / 1001 / 1005  手が出た 96.5%  期待得点差まで 36.3%
  (c) 手1つ  実時間 1.73 / 54 / 95 / 220 / 935  CPU 1.73 / 54 / 94 / 219 / 935  期限内 100.0%
learn_r3.json: 局面 2000  (a) 2000・(b) 期待得点差まで 725・(b) 期待得点差の段が時間切れ 1206・(c) 2000 を native と照合、食い違い 0 []
```

## 制約

- 1スレッド（Web Worker の中で動かす。複数の Worker にそれぞれ読み込めば並列にできるが、メモリは共有しない）。
- 探索の時間制限は呼び出し側が `collect` の合間に時計を見て打ち切る（Python と同じ）。読み切りは `max_ms` を使える。
- 局面の受け渡しは手と引きの再生と、スナップショット（`State` のバイト列。エンジンの版が同じときだけ意味がある）。CPN の読み込みは
  境界に出していない。
