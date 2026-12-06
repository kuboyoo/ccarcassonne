# ccarcassonne 設計

カルカソンヌ（基本72枚・2人対戦）の超高速・省メモリなルールエンジン。`dlcarcassonne`（深層強化学習）が使う。
ルールの正本は `docs/RULES.md`、段階と進捗は `docs/ROADMAP.md`。

## 1. 方針

csplendor / dlsplendor で実測の裏付けがある判断を、最初から取り入れる。

| 判断 | 根拠 |
|---|---|
| 局面は固定長・trivially copyable。探索は make/unmake ではなく「コピーして進める」 | csplendor: vector をなくして複製 40→9 ns。undo は不要 |
| ヒープ確保なし・ポインタなし。局面の生バイト列がそのままスナップショット | 学習側は特徴量ではなくスナップショットを保存する（メモリ約1/7） |
| タイル引きは第一級の確率節点。種類で集約する（24種以下） | dlsplendor: 確率節点＋progressive widening が +15〜18 Elo |
| 手は1種類の packed 整数だけ。版を重ねない | csplendor: 行動空間の版の並存が最大の後悔 |
| Python API は「一括・numpy・ID」。オブジェクトの一覧を返さない | csplendor: 後から約20倍速い一括 API を足すことになった |
| 観測テンソルと合法手 ID は C++ が numpy バッファへ直接書く | dlsplendor: 後から移して大きく速くなった |
| 木探索は C++。多数局を同時に進め、葉をまとめて Python の網へ渡す（collect/apply） | 共有木の tree 並列は捨てる（csplendor: 1スレッドのロックなしに負けた） |
| 表引き。件数だけ・選択だけの専用経路は計測してから足す | KISS。まず単純に作り、マイクロベンチで判断する |
| LTO・PGO は使わない。`-O3` と portable / native の2択 | csplendor: 有意差なし |

## 2. 用語と座標

- 辺: N,E,S,W = 0,1,2,3（時計回り）。座標は x が東、y が北。N=(0,+1)、E=(+1,0)、S=(0,-1)、W=(-1,0)。
- 半辺: `side*2 + h`（h=0,1 は辺の上を時計回りに進む順）。自分の (side, h) は隣の ((side+2)%4, 1-h) に接する。
- 断片（piece）: 1タイル内の地物のかけら。種類は 都市・道・草原・修道院。1タイル最大8個、72枚の合計は243個
  （草原126・道62・都市49・修道院6）。
- 地物（feature）: 断片が盤上でつながった連結成分。
- セル: `cell = ((y + 128) << 8) | (x + 128)`（uint16）。開始タイルは (0,0)。|x|,|y| ≤ 71 なので隣は ±1、±256 で溢れない。
- 回転: `rot` 回、時計回りに90度。同じ形になる回転は除く（`rot < NUM_ROT[type]`、NUM_ROT は 1・2・4）。
- 種類番号 `type` は `data/tiles.json` の並び順（0〜23）。

### 手（唯一の表現）

```
move = (cell << 6) | (rot << 4) | slot        // uint32、22 bit
```

`slot` はミープルの置き場所を、回転後の絶対的な向きで表す（盤面の幾何と揃うので網の方策と相性がよい）。

| slot | 意味 |
|---|---|
| 0 | 置かない |
| 1〜4 | 辺 N,E,S,W に接する都市または道の断片（その断片が接する辺のうち最小のもの） |
| 5〜12 | 半辺 0〜7 に接する草原の断片（その断片が接する半辺のうち最小のもの） |
| 13 | 修道院 |

盤面の切り出し方に依存しないので、網の構成を変えても棋譜と探索の木はそのまま使える。網の方策の添字は
観測のトークンの並びから導く（§7）。

## 3. タイル表（生成物）

`tools/gen_tiles.py` が `data/tiles.json` から `include/ccarcassonne/tiles_generated.h` を作る（`constexpr` の配列）。
生成物はコミットし、作り直して差分が出ないことをテストする。回転の正規化（断片の並び順）は
carcassonne-research の `tiles.py` と同じ規則にする（差分テストで断片番号が一致する）。

- `TYPE_COUNT[24]`、`START_TYPE`、`NUM_ROT[24]`、`TYPE_LETTERS`（UCP の種類の記号 A〜X。`docs/PROTOCOL.md` §2.2）
- (type, rot) ごと: `EDGES`（辺ごと2bit: 1都市・2道・3草原 を1バイトに詰めたもの）、`NUM_PIECES`、
  `SIDE_PIECE[4]`、`HALF_PIECE[8]`、`SLOT_PIECE[14]`（無効は -1）、`MONASTERY_PIECE`、`FIELD_PIECES`（草原の断片のビット）
- (type, rot, piece) ごと: `KIND`、`SIDE_MASK`（4bit）、`HALF_MASK`（8bit）、`PENNANT`、`CITY_ADJ`（草原が接する都市断片のビット）、`SLOT`
- `FIT[256][24]`: 空きマスの要求（辺ごと2bit、0は要求なし）と種類から、置ける回転のビット（4bit）。合法配置は表引き1回。
- `FIT_TYPES[256]`: 要求ごとに、置ける回転が1つ以上ある種類のビット（24bit）。`placeable_mask` は frontier の OR だけ。
- 盤の対称（`docs/OBSERVATION.md`「対称」。sym 0〜7）: `SYM_TYPE[24][8]`（反転で種類が入れ替わる）、
  `SYM_ROT[24][4][8]`（変換後の種類の正規の回転）、`SYM_SLOT[24][4][8][14]`（slot の対応。無効は -1）。
  断片の辺・半辺を移した形を全種類・全回転から探して作る。反転で移る種類どうしの枚数が等しいことを確かめる。

`gen_tiles.py` は表を Python のデータとしても返す（テストが基準と照合し、ヘッダが最新かも確かめる）。

## 4. 局面

```cpp
struct State {            // 目標: sizeof ≤ 4096、trivially copyable、標準レイアウト
  // 進行
  uint8_t phase;          // AWAIT_DRAW / AWAIT_MOVE / OVER
  uint8_t player;         // 手番 0/1
  uint8_t cur_type;       // AWAIT_MOVE のときの手持ちタイル
  uint8_t n_tiles, n_remaining, n_frontier, n_mon;
  uint16_t n_nodes;
  int16_t score[2];
  uint8_t supply[2];      // 手持ちのミープル
  uint8_t remaining[24];  // 山札の種類ごとの残り枚数（公開情報）
  // 置いたタイル（置いた順）
  uint8_t tile_type[72], tile_rot[72];
  uint16_t tile_cell[72], tile_base[72];   // tile_base: そのタイルの最初の断片ノード番号
  // 断片ノード（ノード番号 = tile_base[t] + 断片番号）
  uint16_t comp[243];     // 属する地物の代表ノード（常に最新。find は配列を1回読むだけ）
  uint16_t next[243];     // 同じ地物のノードをつなぐ循環リスト
  uint8_t node_tile[243];
  // 以下は代表ノードでだけ有効
  uint8_t size[243];      // 地物のノード数（小さい方を付け替えるため）
  uint8_t open[243];      // 都市・道の開いた辺の数。0 で完成
  uint8_t meep[243][2];   // 地物にいる各プレイヤーのミープル数
  // 置けるマス（frontier）: タイルに辺で隣接する空きマス
  uint16_t f_cell[146];
  uint8_t f_req[146];     // 4辺の要求（辺ごと2bit）
  uint8_t f_nb[146][4];   // 各辺の隣のタイル番号（なければ 0xFF）
  // 修道院（最大6）
  uint8_t mon_tile[6], mon_cnt[6];   // 周囲8マスの埋まった数
  // 盤上のミープル
  uint16_t meeple_node[2][7];        // 置いた断片ノード（空きは 0xFFFF）
};
```

設計の要点:

- **盤のグリッドを持たない。** セル→タイルの検索が要るのは「新しいタイルの隣の空きマスが、すでに frontier にあるか」だけで、
  `f_cell` の線形走査（最大146個の uint16、SIMD に乗る）で足りる。合法手生成と得点計算は検索を一切しない
  （frontier が隣のタイル番号を持つ）。±72 の全域グリッド（21 KB）もハッシュ表も要らない。
- **地物は「即時付け替え」の連結管理。** 併合のたびに小さい方の地物のノードを循環リストでたどって `comp` を書き換える。
  1局の付け替えの総量は O(n log n)（n=243）で無視できる。`comp` が常に最新なので、合法手生成は const で分岐が少ない。
- **タイル数・盾・草原の接する都市は持たない。** 得点計算のとき（地物ごとに1回）に循環リストをたどって数える。
  地物ごとの集合（72bit のタイル集合、都市の集合）を局面から消せる。
- **山札の並びは持たない。** 種類ごとの残り枚数だけ。引きは外から与える（乱数、または種類の指定）。

## 5. 進行と確率節点

```
init → AWAIT_DRAW ⇄ AWAIT_MOVE → … → OVER
```

- `init(State&, sym = 0)`: 開始タイルを置き、AWAIT_DRAW。`sym` は開始タイルを盤の対称で変換して置く（対称の検証用）。
- AWAIT_DRAW では、置けるタイルが必ず1種類以上残っている（`apply` が保証する。残っていなければ全部捨てて終局）。
- `draw(State&, type)`: 種類を指定して引く（`remaining[type] > 0` かつ置けること）。探索の確率節点の子、棋譜の再生、
  運の補正（実際の引きを別の種類へ入れ替えた局面を作る）に使う。
- `discard(State&, type)`: 置けない種類を1枚捨てる（棋譜の再生用）。
- `draw_random(State&, Rng&) -> type`: ルールどおりの引き。残り全体から一様に1枚選び、置けなければ捨てて繰り返す。
- `chance_outcomes(const State&, types[], weights[]) -> n`: 置ける種類と残り枚数。確率は 残り枚数 / 置ける種類の残り枚数の合計
  （捨てて引き直す過程で最初に出る置けるタイルの分布と厳密に一致する）。
- 近似の範囲: `draw(type)` は「その前に置けないタイルを捨てた枚数」を再現しない（捨てずに山札に残す）。
  置けないタイルは稀（ほぼ終盤だけ）なので探索ではこの近似を使い、実戦・自己対戦・棋譜は `draw_random` と
  `discard` で厳密に進める。
  探索の確率節点の子は、作るときの `chance_outcomes` の重みと合計を持ち、確率節点の値の逆戻しで
  引く確率として使う（`docs/SEARCH.md` §2 の 4）。
- `apply(State&, move)`: 検証なし（探索用）。配置 → ミープル → 得点 → 手番交代 → 山札が尽きたか置けるタイルがなければ終局処理。
  `apply(State&, move, ScoreLog&)` は得点のたびに、得点した地物の全ノードへ 得点者（ビット）と点を書く（棋譜の再生で
  補助の教師を作るときだけ使う。テンプレートで分けるので通常の経路は変わらない）。
- `is_legal(const State&, move)`: 外部入力用。Python binding の `apply` は検証つき、`apply_trusted` は検証なし。
- 勝敗（`docs/RULES.md`「勝敗」）: `winner(const State&) -> 0 か 1`（終局の局面）は `winner_by_margin(score[0] − score[1])`
  で、`winner_by_margin(margin)` は margin > 0 なら 0、それ以外（同点を含む）は 1。勝者を決めるのはこの2つだけで、探索の
  終局の値・読み切り・棋譜の結果・ベンチの勝ち数はすべてこれを使う。規則の版 `RULES_VERSION`（現行 2）も同じ所に置く。

### 合法手生成

**合法手は必ず網羅的に列挙する。** ルール上置ける「マス × 回転 × ミープルの置き場所（置かないを含む）」を1つ残らず返し、
エンジンの側で手を間引かない（完成する地物に置く手、得にならない手も含む）。間引きは探索や網の仕事。
省くのは、回して同じ形になる回転の重複だけ（結果の局面が同一）。網羅性は §6 の「合法手の網羅」で確かめる。

frontier の各マスについて `FIT[f_req][cur_type]` で置ける回転を得る。手持ちがあれば、そのマスの4辺の隣の地物について
`detail::occupancy` を1回だけ求め（回転に依存しない）、回転ごとにミープルを置ける断片を `detail::free_pieces`
（`gen_moves` と `is_legal` が共有する唯一の判定）で求める。

- `occupancy`: 占有された隣の地物に接する辺（4bit）・半辺（8bit）。半辺が1つでも占有なら、空きの隣の草原のうち
  2つ以上の半辺に接するもの（同じ `comp`）の半辺 `shared` も求める（遅い道が要るかの印。乱択の対局の局面で、手持ちがあり置けるマスの約2%）。
- 速い道（直接の判定）: 占有の辺・半辺に接するこのタイルの断片（`SIDE_PIECE` / `HALF_PIECE` を占有のビットだけ引く）
  以外は置ける。修道院は常に置ける。
- 遅い道: 占有は置いた後のつながった範囲で見る（`docs/RULES.md`「占有の判定」）。`shared` があり、直接の判定で置けない
  草原の断片と置ける草原の断片（`FIELD_PIECES`）が両方あるときだけ、半辺ごとの隣の草原の代表（`comp`）を引き直し、
  代表を共有する断片どうしをつないで（草原の断片は最大4つ、閉包まで）置けないことを伝える（`detail::linked_fields`。
  稀なので呼び出しの外に出す）。都市・道では起きない（同じ所）。
- `apply` は検証しない（先方の履歴の再生で、先方が合法とした手も同じ意味で適用できる）。

- `gen_moves(const State&, uint32_t* out) -> n`（上限 `MAX_MOVES` = 146マス×4回転×(置かない＋8断片) = 5,256）
- `placeable_mask(const State&) -> uint32_t`（置ける種類のビット）
- `random_move(const State&, Rng&) -> move`（全合法手から一様）

### 着手

1. 手のセルを `f_cell` から探す。タイルとノードを追加する（都市・道の `open` は接する辺の数）。
2. 4辺について、隣がタイルなら都市・道の断片と草原の半辺2つを併合する（都市・道は `open` を2減らす）。
   隣が空きなら frontier を足すか更新する（要求と隣のタイル番号）。
3. 置いたマスを frontier から外す（末尾と入れ替え）。
4. 既存の修道院のうち隣接（チェビシェフ距離1）するものの `mon_cnt` を増やす。置いたタイルが修道院なら、
   置かれたタイルを走査して自分の `mon_cnt` を数える。
5. ミープルを置く（`meep`、`supply`、`meeple_node`）。
6. 得点: 置いたタイルの都市・道の断片の地物で `open == 0` のもの、`mon_cnt == 8` の修道院。ミープルがいる地物だけ
   循環リストをたどって得点を求め、最多の側に加点し、ミープルを返す。
7. 手番交代。山札が空か、残りに置ける種類がなければ、残りを捨てて終局処理（`meeple_node` の地物を得点）。

`projected_scores(const State&, int out[2])` は「今終局したら」の得点（局面は変えない）。終局後は確定得点。
`projected_breakdown(const State&, int out[2][BREAKDOWN])`（`BREAKDOWN` = 6）はその内訳で、プレイヤー p ごとに、
いま終局したときに得る分を項目に分ける。採点の筋は1つ: 地物の終局時の得点は `detail::end_parts`（項目ごとに
`add(項目, 値)` を呼ぶ）だけが求め、`projected_breakdown` は項目ごとに、`projected_scores` と終局処理の `finish` は
`end_points`（`end_parts` の値の和）で足す。盤上のミープルの地物を重複なく集める走査も `detail::for_each_occupied` の1つ。
`projected_scores` が内訳の配列を作らないのは、探索・読み切り・観測が呼ぶので速さを落とさないため（§10 の計測）。

| 添字 | 名前 | 数え方（盤上のミープルがいる地物を代表で重複なく。最多の側、同数なら両者に入れる。[5] だけは別） |
|---|---|---|
| 0 | `BD_CITY_TILES` | 未完成の都市のタイルの数（相異なるタイル。1枚で2断片でも1） |
| 1 | `BD_CITY_PENNANTS` | 未完成の都市の盾の数 |
| 2 | `BD_ROAD` | 未完成の道の点（タイルの数） |
| 3 | `BD_MONASTERY` | 未完成の修道院の点（1＋周囲のタイルの数） |
| 4 | `BD_FIELD` | 草原の点（3 × 接する完成都市の数） |
| 5 | `BD_FARMERS_LT3` | 接する完成都市が3未満の草原にいる p のミープルの数（最多かどうかに関係なく、p のミープル1個 = 1） |

- 不変条件: `score[p] + out[p][0] + … + out[p][4] == projected_scores[p]`（どの局面でも）。
- 盤上のミープルは必ず未完成の都市・道・修道院か草原にいる（完成した都市・道・修道院は着手の中で得点してミープルを返す）。
  終局処理は残りの地物の得点を `score` に足してミープルを全部返すので、終局後の内訳は全部 0。

- 未完成の地物（終局時・`projected_breakdown`）は、`meeple_node` から地物の代表を重複なく集めて数える。草原は
  ノードごとの `CITY_ADJ` から都市の代表を重複なく集め、`open == 0` のものを数える。
- 乱数 `Rng` は splitmix64。範囲の一様整数は 64bit 乗算の上位（偏りは 2^-64 程度で無視する）。

### Python binding（M1 の最小）

`ccarcassonne`（拡張 `ccarcassonne._core`）。手は packed 整数のまま扱い、オブジェクトの一覧は返さない。

- `Game()`（init 済み）、`copy()`、`snapshot() -> bytes`、`Game.from_snapshot(bytes)`
- 読み出し: `phase`（`AWAIT_DRAW`=0 / `AWAIT_MOVE`=1 / `OVER`=2）、`player`、`cur_type`、`scores`、`supply`、
  `remaining`（24要素）、`tiles() -> int32[n,4]`（置いた順の x, y, type, rot）、
  `meeples() -> int32[n,4]`（盤上のミープルの player, x, y, slot。網羅のテストが占有を独立に求めるのに使う）
- 引き: `draw(type)`、`discard(type)`（ともに検証つき、不正なら `ValueError`）、`draw_random(Rng) -> type`、
  `chance_outcomes() -> (types, weights)`、`placeable_mask()`
- 手: `legal_moves() -> uint32[n]`、`is_legal(move)`、`apply(move)`（検証つき）、`apply_trusted(move)`、
  `projected_scores()`
- 補助: `Rng(seed)`（`below(n)` は [0, n) の一様整数）、`pack_move(x, y, rot, slot)`、
  `unpack_move(move) -> (x, y, rot, slot)`、定数 `NUM_TYPES`・`START_TYPE`
- 勝敗: `Game.winner() -> 0 か 1`（終局でなければ `ValueError`）、`winners(final_scores) -> int8[G]`（[G,2] の最終得点の
  局ごとの勝者。棋譜の束の `final_scores` から席ごとの勝ち数を数える用）、定数 `RULES_VERSION`（`docs/RULES.md`「勝敗」）

### Python binding（M2 で足したもの）

仕様は `docs/OBSERVATION.md`「API」。

- `Game(sym=0)`、`transform_move(move, type, sym)`、`transform_type(type, sym)`
- `encode(states, syms, T, threads=0)`、`encode_positions(games, game_index, ply, phase, syms, T, threads=0)`
- `greedy_move(game, rng, epsilon=0.0, meeple_cost=0.0) -> move`、
  `play_greedy_games(n, seed, epsilon=0.0, meeple_cost=0.0, threads=0) -> 棋譜の束（dict）`（epsilon・meeple_cost は
  スカラーか、席ごとの2要素（先手・後手））
- `OBSERVATION_VERSION`、`OBSERVATION_FINGERPRINT`、`token_feature_names()`、`global_feature_names()`

### Python binding（M3 で足したもの）

仕様は `docs/SEARCH.md` §3。

- `SearchConfig(slots, leaf_batch, threads, c_puct, fpu_reduction, vl_penalty, pw_c, pw_alpha, dirichlet_total_alpha,
  dirichlet_epsilon, sym_mode, token_multiple, root_expand_all)`（キーワード引数、既定値は `docs/SEARCH.md` §3）
- `SearchSession(config)`: `set_root(slot, game, simulations, noise, seed)`、`all_done()`、`collect() -> dict`、
  `apply(priors, values) -> 終えた slot`（int32）、根の統計 `root_moves(slot)`・`root_visits(slot)`・`root_q(slot)`・
  `root_priors(slot)`・`root_value(slot)`・`root_raw_value(slot)`・`simulations(slot)`、検証用の `check_tree(slot)`、
  診断用の木の統計 `tree_stats(slot) -> dict`（探索の動作は変えない）

### Python binding（M4 で足したもの）

仕様は `docs/SOLVER.md`「API」。

- `solve(game, max_ms, threads, max_nodes=0, exact=True, score_diff=True, prune=True, moves=None) -> dict`（終盤の読み切り。GIL 解放）、
  `solve_batch(games, max_ms, threads, max_nodes=0, exact=True, score_diff=True) -> dict`（局面ごとに並列）
- 状態の定数 `PROVEN_WIN`・`PROVEN_LOSS`・`SOLVED`・`TIMEOUT`・`UNPROVEN`

### Python binding（M5 で足したもの）

仕様は `docs/PROTOCOL.md`（UCP の表記と棋譜）。表記の読み書きは Python（`python/ccarcassonne/ucp.py`）で、C++ に足したのは
表と CPN の復元の入口だけ。不正な入力はすべて `ValueError`。

- C++: `TYPE_LETTERS`（種類番号の順の24文字 `A`〜`X`）、`tile_table() -> dict`（`count` [24]、`num_rot` [24]、断片ごとの
  `kind`・`side_mask`・`half_mask`・`slot` [24,4,8]、`num_pieces` [24,4]）、
  `Game.from_public(placements, scores, discards, hand) -> Game`（`placements` int32 [n,5] は開始タイルを含む置いた順の
  x, y, type, rot, slot。`discards` は種類ごとの枚数 [24]、`hand` は種類・`-1`（引く前）・`-2`（終局）。`docs/PROTOCOL.md` §6）
- 手と引き: `format_move(move, type) -> str`・`parse_move(text, type) -> move`（正準形へ直す。合法かは見ない）、
  `format_turn(discards, draw, move=None) -> str`・`parse_turn(text) -> (discards, draw, move か None)`（捨ては種類番号の昇順）、
  `play_turns(game, text)`（`position ... moves` の列を検証つきで進める。最後だけ `<種類>` 単独を許す）
- 局面: `to_cpn(game) -> str`、`from_cpn(text) -> Game`
- 棋譜: `KifuMove(player, discards, draw, move, ms=None, comment="")`、
  `Kifu(moves, result, final_scores, headers={}, position="startpos")`（`headers` は `Format`・`Players` 以外のキー）、
  `build_kifu_text(kifu) -> str`、`parse_kifu_text(text) -> Kifu`、`replay_kifu(kifu) -> Game`（再生して結果を照合し、
  最後の局面を返す。読み書きの両方が使う）、`kifus_from_bundle(games) -> list[Kifu]`、`bundle_from_kifus(kifus) -> dict`

### Python binding（定点の相手の評価関数用に足したもの）

学習側が手作りの評価関数つきの探索（Heyden 2009 の Star2.5）を Python で再現するための、読むだけの関数。仕様は §5（内訳）と §7（`best_move_by`）。

- `Game.projected_breakdown() -> int32[2, 6]`
- `best_move_by(game, weights) -> (move, value)`、`best_move_by_batch(games, weights, threads=0) -> (moves uint32[n], values float64[n])`
  （`weights` は float64 [2, 8]。GIL 解放。batch は局面ごとに並列で、どの局面も AWAIT_MOVE であること）
- `random_playouts(game, n, seed, threads=0) -> int32[n]`（乱択の終局まで n 本。最終得点差は呼んだ局面の手番の人 − 相手。
  局面は変えない。終局の局面なら確定の差。i 本目は `Rng(seed + i)` で、引きは `draw_random`・手は `random_move`。スレッド数に依らない。GIL 解放）

## 6. 検証

1. **タイル表**: 生成した表が、carcassonne-research の `tiles.py` から書き出した基準（`tests/data/variants_reference.json`）と一致。
   枚数の合計72。`FIT` は 256×24 の全通りを素朴な判定と照合。`gen_tiles.py` で作り直して差分が出ない。
   占有の判定の遅い道が草原でだけ要ること（2辺以上に接する都市・道の断片を持つタイルに同じ種類の断片がないこと）を
   タイル定義から確かめる。
2. **手書きの場面**: ルールの各項（都市・道・修道院の完成、盾、同数、1枚で2断片の数え方、草原、占有の判定、
   置けないタイルの捨て、終局）を1つずつ。
3. **参照実装との差分**: carcassonne-research の Python エンジン（独立実装と100局全手一致）で作った基準の棋譜
   （`tools/gen_reference_traces.py`、`tests/data/traces_*.jsonl.gz`）を再生し、毎手、合法手の集合・得点・手持ちの
   ミープル・捨て札・終局が一致。全手の一覧つき30局＋合法手はハッシュだけの1,000局。ミープルを置く確率を
   変えた乱択（0.3 と 0.9）で作る。テストの実行時に carcassonne-research は要らない。
   - 先方の合法手の判定は規則より緩い（`docs/RULES.md`「占有の判定」）。生成では、先方の合法手から「先方のエンジンで
     タイルだけ置いた（`_put_tile`）後、その断片の地物にミープルがいる手」を先方自身の状態で判定して除き、除いた後の
     集合を基準の合法手とし、手もその集合から選ぶ（配置は一様、ミープルは確率 `meeple_prob` で置ける断片から一様）。
     除いた手は手ごとに記録する（`legal` の局は `excluded` に一覧、ハッシュの局は `n_excluded`）。
   - 手の変換: 参照の variant 番号＝回転数。piece → slot は「都市・道: 1+最小の辺」「草原: 5+最小の半辺」「修道院: 13」。
   - 参照は山札の並びを持ち内部で引くので、引くたびに「捨てた種類の列」と「引いた種類」を記録し、こちらは
     `discard` / `draw` で再生する。終局の手は引きを記録せず、残りの捨ては `apply` の終局処理が行う。
   - 1局は JSON 1行: `seed`、`meeple_prob`、初手前の `disc`・`draw`、手ごとに `move`、着手後の `scores`・`supply`・
     `proj`（projected_scores）・`player`・`disc`・`draw`（終局なら null）、着手前の合法手（`legal` は昇順の全一覧、
     ハッシュの局は `n_legal` と `legal_hash` = 昇順の uint32 リトルエンディアン列の blake2b 8バイト）と除いた手
     （`excluded` は昇順の一覧、ハッシュの局は `n_excluded`）。
4. **合法手の網羅**: エンジンの表引きや frontier を使わない素朴な判定（テスト側の独立実装。盤上の全タイルの周囲の
   全マス × 4回転 × 14個の slot を1つずつ、タイル定義から直接ルールどおりに判定。占有は、タイルを置いた後の盤で
   地物をつないでから、その断片の地物にミープルがいるかを見る）で作った合法手の集合と、
   `gen_moves` の結果が、乱択の対局の毎手で完全に一致（回転の重複は局面が同一であることを確かめて同一視）。
   `is_legal` は全候補について `gen_moves` に含まれるかどうかと一致。占有の判定の手書きの場面（`docs/RULES.md` の例）と、
   乱択の対局でミープルつきの手を置いた直後（得点の前）にその地物のミープルが置いた1個だけであること（テスト側の独立実装で）も見る。
5. **性質**: `static_assert`（サイズ・trivially copyable）、複製の独立性、スナップショットの往復、
   `chance_outcomes` と `draw_random` の分布の一致、ミープルの保存（手持ち＋盤上＝7）、置いた枚数＋残り＋捨て＝72。
6. **サニタイザ**: C++ の自己検査（`tests/native/selfcheck.cpp`、乱択10,000局でミープル保存・72枚の保存・
   comp/next/size の整合・frontier の整合を確かめる）を、`CCARCASSONNE_SANITIZE=ON` の ASan/UBSan ビルドでも回す。
7. **観測（M2）**: 対称（`docs/OBSERVATION.md`「検証」）、テスト側の独立実装（盤全体の Union-Find から地物を
   求め直し、補助の教師は「地物に置かれたミープルは得点まで残る」ことから終局の盤と手の列だけで求める）との全要素一致、
   手書きの場面、`encode_positions` と1手ずつの再生・`encode` との一致、スレッド数に依らないこと。
8. **木探索（M3）**: `docs/SEARCH.md` §4。自己検査は探索の不変条件の反復（多スレッドの collect/apply を含む）も回し、
   `CCARCASSONNE_TSAN=ON` の TSan ビルドでも回す。
9. **性能**: `pytest -m performance` と `bench/` に分ける。倍率は同じ実行内の比で出す。
10. **終盤の読み切り（M4）**: `docs/SOLVER.md`「検証」。自己検査は乱択の終盤の読み切り（スレッド数・枝刈りの有無で
   ビット一致、証明と厳密値の整合）も回す。
11. **UCP の表記と棋譜（M5）**: `docs/PROTOCOL.md` §6。
12. **勝敗**（`tests/test_rules.py`）: 乱択と貪欲法の対局の終局で `winner`・`winners` が「得点の多い方、同点は後手」と
   一致し（同点の局を含む）、終局の前は `ValueError`。`RULES_VERSION` が 2。探索の終局の値（同点で終わる手しかない局面で
   先手番の根の値が −1 側、後手番が +1 側）と読み切り（同点の終盤で先手番の勝つ確率 0、後手番 1）の符号。
   同点の終局が木に現れない中盤の探索（訪問数・Q・根の値）が規則を変える前（0136ddf）とビット一致（その版で求めた
   ハッシュを固定）。観測の fingerprint `17b91db71a60a30e` も固定する（勝敗の規則は観測を変えない）。
13. **終局の採点の内訳と線形の評価**（`tests/test_linear.py`）: 乱択と貪欲法の対局の全局面（引く前・置く前・終局）で
   不変条件、テスト側の独立実装（盤全体の Union-Find と `meeples()`）との内訳の全要素一致、手書きの場面（未完成の都市の
   タイルと盾、同数の道、修道院、草原と [5]）。`best_move_by` は Python で同じ式を全合法手に回した結果と値・手（同値の
   選び方を含む）がビット一致し、`best_move_by_batch` は1局面ずつと一致。`projected_scores` の差の重みで `greedy_move`
   （費用0）と同じ値の手を選ぶ（最大が1手なら同じ手）。`random_playouts` は Python で同じ乱数で打った結果と一致し、
   スレッド数に依らない。

## 7. 観測と方策の添字（M2）

仕様の正本は `docs/OBSERVATION.md`（トークンの列。窓に切り出した平面は使わない）。エンジンは次を持つ。

- 局面の束の符号化（局面ごとに盤の対称 `sym` を指定、C++ が numpy へ直接書く、GIL 解放）。`include/ccarcassonne/observation.h`。
- 棋譜の束からの一括の再生と符号化（学習の replay 用）。再生した最終得点を棋譜の値と照合する。局面ごとに、その局を
  初めから終局まで `ScoreLog` つきで再生し、途中で指定の局面を写し取る（局ごとにまとめない。1局面あたり約72手の再生）。
- 手と方策の添字の対応、盤の対称による手の変換（タイル集合は反転で閉じている）。
- 符号化の版と fingerprint（チェックポイントと棋譜に持たせる）。
- 立ち上げ用の貪欲法: `greedy_move(state, rng, epsilon, meeple_cost)`。全合法手を置き、
  「今終局したときの得点差 − meeple_cost × その手による自分の手持ちのミープルの増減（置く前 − 置いた後）」が最大の手を選ぶ（同点は乱択、
  確率 epsilon で一様な乱択）。meeple_cost が 0 だと置けるかぎりミープルを置いて使い切り、基準として弱すぎる
  （学習側の実測: 手番の62%を手持ち0で迎える）。貪欲法同士の対局を一括で打って棋譜の束を返す
  `play_greedy_games(n, seed, epsilon, meeple_cost, threads)` も持つ。meeple_cost と epsilon は席ごとに変えられる（総当たり用。
  席ごとの勝敗は棋譜の束の final_scores を `winners` に渡して分かる）。学習側の定点の相手（Greedy）と立ち上げデータに使う。
  - 実装は `include/ccarcassonne/greedy.h`。費用は meeple_cost ×（置く前の自分の手持ち − 置いた後の自分の手持ち）で、
    切らない（負にもなる）。ミープルを置かずに地物を完成させて以前のミープルが戻る手は、戻った数 × meeple_cost だけ加点され、
    置いたミープルが完成で即座に戻る手は 0。手持ちの増減を対称に扱う（学習側の実測: 各2,000局で、切らない版が切る版に
    0.524±0.008。公式の Greedy は「切らない、費用 2.5」）。meeple_cost は実数で、0 なら費用なし。
  - epsilon の判定は `rng.next()` の上位53bit を [0,1) の実数にして比べる（epsilon = 0 なら乱数を使わない）。
  - `play_greedy_games` の引きは `draw_random`（捨てつき）で、捨ても記録する（手ごとに種類の昇順）。局 i の乱数は
    `Rng(seed)` の i 番目の出力を種にする（スレッド数に依らず同じ棋譜）。
- 線形の評価による1手読み: `best_move_by(state, w[2][LINEAR_FEATURES], value)`（`LINEAR_FEATURES` = 8、`greedy.h`）。
  AWAIT_MOVE の局面で、各合法手を置いた直後の局面（置いて終局になる手は終局後の局面）の特徴の線形結合が最大の手を返す。
  - 特徴はプレイヤーごとに8個: f = [`score`, `projected_breakdown` の [0]〜[5], `supply`]。
  - 値 = Σ_{k=0..7} (w[0][k]·f_自分[k] + w[1][k]·f_相手[k])（自分は置く側＝置く前の手番の人。0 から始めて k の昇順に、各 k で
    自分・相手の順に double で足す。ISO の C++17 で積和を FMA にまとめないので、Python で同じ順に足した値とビット一致する）。
  - 同値は `gen_moves` の順で先の手（乱数を使わない）。
  - w = [[1,1,1,1,1,1,0,0],[−1,−1,−1,−1,−1,−1,0,0]] は「確定得点＋内訳 [0]〜[4] の和の差」＝ `projected_scores` の差で、
    `greedy_move(epsilon=0, meeple_cost=0)` と同じ値の手を選ぶ（同値の選び方だけが違う。貪欲法は乱択、こちらは先の手）。

## 8. 木探索（M3）

仕様の正本は `docs/SEARCH.md`。実装は `include/ccarcassonne/search.h`（ヘッダだけ）。

- 多数局ロックステップ: `collect()` が探索中の全 slot の木を降りて葉を集め、観測（`encode` と同じ配列）と合法手 ID を
  平らな配列で返す。Python が網を1回実行し、`apply()` が事前確率と価値を返す。slot ごとにスレッドへ分け、ロックなし、
  決定的（seed が同じならスレッド数・slot の割り当てに依らず根の統計がビット一致）。
- 「置く → 引く」の2層。辺が確率節点を兼ね、引きの子は種類で集約し、progressive widening で足す。
  引きの標本は常に同じ深さの辺どうしで共通の乱数を使う（`docs/SEARCH.md` §2 の 3）。c_puct の既定は 0.25（同 §2「既定の根拠」）。
- 葉を束ねるときの virtual loss は訪問数に足し、Q には `vl_penalty · vl / (N + vl)` の罰として入れる（大きさを設定で変えられる。
  `docs/SEARCH.md` §2 の 1）。
- 葉は確率節点（置いた直後）で価値を評価し、再訪で引きの子を足して決定節点で方策と価値を評価する
  （`dlcarcassonne/docs/DESIGN.md` §4）。終局は最終得点から厳密な値。
- 確率節点の値は、評価済みの子の値を引く確率で重み付けし、残りの確率を最初の評価に配る。決定節点は辺の今の値の
  訪問数での平均（`docs/SEARCH.md` §2 の 4）。訪問数での平均の方式は学習側の直接対局で強さが同等（各400局の3本の平均で
  確率の重み付けの得点率 0.512 ± 0.013。規則の版 1（同点は引き分け）での値）だった一方、根の Q の seed によるぶれが大きかったので消した。
- 節点と辺は添字で指す配列（各24バイト。辺は手・子の数・状態を32ビットに詰め、最初の評価を16ビットで持つ）。slot の置き場は `set_root` のたびに使い回す。手をまたぐ木の再利用はしない
  （dlsplendor で有無の差なし）。
- 根の統計（全合法手の訪問数・Q・事前確率、根の値）、探索数、葉の束の大きさを外から変えられる。時間制限は Python が
  `collect` の合間に見る。`apply` が探索を終えた slot を返すので、探索数の違う局を混ぜて回せる。
- 対局基盤（先後入れ替え・seed での再現）は学習側（Python）が `SearchSession` の上に作る。

## 9. 構成

```
data/tiles.json                 タイル定義
tools/gen_tiles.py              tiles_generated.h を作る
tools/gen_reference_traces.py   基準の棋譜を作る（carcassonne-research が要る）
tools/gen_ucp_reference.py      UCP の表記の基準データ（tests/data/ucp/）を作る
include/ccarcassonne/           ヘッダだけのコア（tiles_generated.h、engine.h、observation.h、greedy.h、search.h、solver.h）
src/bindings.cpp                pybind11
python/ccarcassonne/            Python パッケージ（ucp.py は UCP の表記と棋譜）
tests/                          pytest（tests/native/ は C++ の自己検査、tests/data/ は基準の棋譜・タイル表・UCP の表記）
bench/                          マイクロベンチ（bench_wasm.mjs は WASM）
wasm/                           ブラウザ用の WebAssembly の C の境界・JS の包み・先方の JS エンジンとの変換（docs/WASM.md）
```

CMake を正とし、Python の拡張は同じ CMakeLists から作る（scikit-build-core、`pyproject.toml`。pytest の設定と
`performance` マーカーもここ）。CMake 単体（`SKBUILD` なし）では自己検査 `selfcheck` とベンチ `bench_playout`・`bench_search` を作る。
`CCARCASSONNE_SANITIZE=ON` で ASan/UBSan、`CCARCASSONNE_TSAN=ON` で TSan の自己検査を作る。C++17、`-O3`、
`CCARCASSONNE_NATIVE=ON` で `-march=native`（手元用）。Emscripten の toolchain（`emcmake cmake`）では `wasm/` の対象だけを作る（`docs/WASM.md`）。

## 10. 性能目標（M1、1スレッド、native）

| 項目 | 目標 | M1 の実測（2026-11-24、`bench_playout`） |
|---|---|---|
| `sizeof(State)` | ≤ 4,096 バイト | 3,722 バイト |
| 乱択の対局（全合法手から一様、ミープルあり） | ≥ 200万手/秒（約2.8万局/秒） | 264〜273万手/秒（3.7〜3.8万局/秒） |
| 局面の複製 | ≤ 100 ns | 30〜32 ns |

合法手生成（中盤、約35手）は約55 ns。Python binding 経由の乱択（`legal_moves` → `apply_trusted`）は約1.1万局/秒。

- 占有の判定を置いた後のつながりで見る修正（2026-12-06、`docs/RULES.md`「占有の判定」）の前後（負荷平均 11〜15、同じ CPU に固定して交互に）:
  `bench_playout` の乱択は中央値 182万 → 184万手/秒（9回ずつ。揺れの範囲で差なし）。決まった約500局面（乱択の対局の全局面から
  間引き、平均約40手）の `gen_moves` は中央値 58.9 → 65.5 ns（約1割遅い。遅い道に入るのは判定の呼び出しの約1%）。

carcassonne-research との比較（Python 版・Numba 版・探索）は `docs/BENCHMARK.md`。

### M2 の計測（2026-11-25、24コア。ほかのジョブで負荷平均 4〜23 と揺れていたので、絶対値は控えめに読む）

`pytest -m performance`（拡張は portable の `-O3`）。中盤（30手目）の局面、T=128、sym は乱択。

| 項目 | 1スレッド | 全スレッド |
|---|---|---|
| `encode` | 15.8万局面/秒（負荷平均16）、10.9万（負荷平均23） | 81万局面/秒（負荷平均16）、22万（負荷平均23） |
| `encode_positions`（1局面ごとに終局まで再生） | 4.4万局面/秒、3.0万 | 28万局面/秒、10万 |
| `play_greedy_games`（meeple_cost=0） | 1,083局/秒、724 | 1.08万局/秒、3,545 |

- 通常の `apply` は M2 で遅くなっていない: 得点の記録はテンプレートで分けてあり、`apply` の機械語は M1 と同じ大きさ
  （0xf8b バイト、レジスタの割り当てだけが違う）。同じ3万局を打つ固定量の計測（同じ CPU に固定、5回の最小）で
  M1 0.8536 秒・M2 0.8539 秒。
- `bench_playout`（時間で区切る）は、負荷平均4のとき M1 の実行ファイル 266万手/秒に対して M2 253万手/秒と約5%低く
  出た。違いは `apply` ではなくベンチの `main` のインライン展開（`main` の機械語の大きさが変わる）で、負荷が戻った
  後の計測では大小が逆転するほど揺れた（180万〜265万）。静かなときに測り直す。
- 2026-11-25 の測り直し（`docs/BENCHMARK.md` の生の出力）: 静かな時間が取れず、負荷平均 9 のまま M1（978ebbc）と HEAD
  （3ad90f9）の `bench_playout` を同じ CPU（`taskset -c 4`）で交互に15回。中央値 M1 229万・HEAD 217万手/秒、最大 M1 263万・
  HEAD 250万、組ごとの比（HEAD/M1）の中央値 0.949。負荷のもとでも約5%低いのは変わらないが、揺れ（131万〜263万）が差より
  大きく、`perf` は権限（perf_event_paranoid=4）で使えないので命令数での確認もできていない。静かなときの測り直しは未了。
- 貪欲法の meeple_cost（各200局の自己対局、`play_greedy_games`。費用を max(0, …) で切っていた当時の定義）: 手持ち0で迎える手番の割合は 費用0 で62%、
  0.5 で57.5%、1.0 で53%、3.0 で14%。費用0 の貪欲法との対局（1000局、先後半々）の勝率は 0.25 で54.4%、
  0.5 で54.4%、1.0 で55.6%、2.0 で60.6%。

### 終局の採点の内訳と線形の評価の計測（2026-12-02、24コア。ほかのジョブで負荷平均 8〜20 と揺れていた）

- `projected_scores` の前後（`detail::end_parts` で筋を共有する前の 8d74094 と後。乱択の途中局面 1,024 個を回す固定量の計測を同じ CPU に
  固定して交互に、各回の最小）: portable の `-O3`（Python の拡張と同じ）で中央値 376 → 379 ns（組ごとの比の中央値 1.008）、
  `-march=native` で 323 → 316 ns（同 0.976）。揺れの範囲で、遅くなっていない。最初に試した「内訳の配列を作って足す」形と
  「項目と値を返す」形は portable で 3〜4% 遅かったので、項目ごとに `add` を呼ぶ形にした。
- `bench_playout`（native、中盤＝乱択30手の後の 256 局面、合法手は平均 30.4、負荷平均 20 で6回の最小）: `projected_scores` 135 ns、
  `projected_breakdown` 134 ns、`best_move_by` 10.2 µs/局面（合法手1つあたり約 0.34 µs。大半は手ごとの複製・`apply`・内訳）。
- Python から（`pytest -m performance -k linear`、portable、中盤＝貪欲法 epsilon 0.3 の30手の後の 256 局面、負荷平均 8〜20）:
  `Game.projected_breakdown()` 0.43〜0.83 µs/回（numpy の配列を作る分）、`projected_scores()` 0.31〜0.50 µs/回、`best_move_by` 12〜19 µs/回、
  `best_move_by_batch`（1スレッド）11〜17 µs/局面、`random_playouts`（1スレッド）4.3〜6.4万本/秒。

