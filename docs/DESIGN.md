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

盤面の窓に依存しないので、網の構成を変えても棋譜と探索の木はそのまま使える。網の方策の添字は
観測の窓から導く（§7）。

## 3. タイル表（生成物）

`tools/gen_tiles.py` が `data/tiles.json` から `include/ccarcassonne/tiles_generated.h` を作る（`constexpr` の配列）。
生成物はコミットし、作り直して差分が出ないことをテストする。回転の正規化（断片の並び順）は
carcassonne-research の `tiles.py` と同じ規則にする（差分テストで断片番号が一致する）。

- `TYPE_COUNT[24]`、`START_TYPE`、`NUM_ROT[24]`
- (type, rot) ごと: `EDGES`（辺ごと2bit: 1都市・2道・3草原 を1バイトに詰めたもの）、`NUM_PIECES`、
  `SIDE_PIECE[4]`、`HALF_PIECE[8]`、`SLOT_PIECE[14]`（無効は -1）、`MONASTERY_PIECE`
- (type, rot, piece) ごと: `KIND`、`SIDE_MASK`（4bit）、`HALF_MASK`（8bit）、`PENNANT`、`CITY_ADJ`（草原が接する都市断片のビット）、`SLOT`
- `FIT[256][24]`: 空きマスの要求（辺ごと2bit、0は要求なし）と種類から、置ける回転のビット（4bit）。合法配置は表引き1回。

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

- `init(State&)`: 開始タイルを置き、AWAIT_DRAW。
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
- `apply(State&, move)`: 検証なし（探索用）。配置 → ミープル → 得点 → 手番交代 → 山札が尽きたか置けるタイルがなければ終局処理。
- `is_legal(const State&, move)`: 外部入力用。Python binding の `apply` は検証つき、`apply_trusted` は検証なし。

### 合法手生成

frontier の各マスについて `FIT[f_req][cur_type]` で置ける回転を得る。手持ちがあれば、そのマスの4辺の隣の地物が
占有されているか（辺4bit＋半辺8bit）を1回だけ求め（回転に依存しない）、回転ごとに各断片の
`SIDE_MASK` / `HALF_MASK` と重ならなければ置ける。修道院は常に置ける。

- `gen_moves(const State&, uint32_t* out) -> n`（上限 `MAX_MOVES`）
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

`projected_scores(const State&, int out[2])` は「今終局したら」の得点（局面は変えない）。

## 6. 検証

1. **タイル表**: 生成した表が、carcassonne-research の `tiles.py` から書き出した基準（`tests/data/variants_reference.json`）と一致。
   枚数の合計72。`FIT` は 256×24 の全通りを素朴な判定と照合。
2. **手書きの場面**: ルールの各項（都市・道・修道院の完成、盾、同数、1枚で2断片の数え方、草原、占有の判定、
   置けないタイルの捨て、終局）を1つずつ。
3. **参照実装との差分**: carcassonne-research の Python エンジン（独立実装と100局全手一致）で作った基準の棋譜
   （`tools/gen_reference_traces.py`、`tests/data/traces_*.jsonl.gz`）を再生し、毎手、合法手の集合・得点・手持ちの
   ミープル・捨て札・終局が一致。全手の一覧つき30局＋合法手はハッシュだけの1,000局。ミープルを置く確率を
   変えた乱択（0.3 と 0.9）で作る。テストの実行時に carcassonne-research は要らない。
4. **性質**: `static_assert`（サイズ・trivially copyable）、複製の独立性、スナップショットの往復、
   `chance_outcomes` と `draw_random` の分布の一致、ミープルの保存（手持ち＋盤上＝7）、置いた枚数＋残り＋捨て＝72。
5. **サニタイザ**: C++ の自己検査（乱択10,000局で不変条件を確かめる）を ASan/UBSan で回す。
6. **性能**: `pytest -m performance` と `bench/` に分ける。倍率は同じ実行内の比で出す。

## 7. 観測と行動の添字（M2）

- `encode(const State&, W, planes*, globals*)`: 外接矩形の中心に合わせた W×W の窓に、手番側から見た平面を書く。
  平面の仕様は `dlcarcassonne/docs/DESIGN.md` と合わせて M2 で確定する。地物の集計（開いた辺の数、タイル数、
  ミープルの多数派、完成の有無）を各マスの辺・半辺ごとに書き、網が連結成分を数え直さなくて済むようにする。
- 方策の添字: `((wy*W + wx)*4 + rot)*14 + slot`。窓の外の手は添字を持たない（合法手 ID の一覧から外れる。
  エンジン自体は窓の外も正しく扱う）。乱択300局の外接矩形の一辺は中央値15・最大19。
- 盤の対称（回転4×反転2）の変換表を持つ（学習データの水増し用。タイル集合は反転で閉じている）。
- 符号化の版と fingerprint を返す（チェックポイントと棋譜に持たせる）。
- スナップショットの束から特徴量を一括で作る（`encode_snapshots`、GIL 解放）。

## 8. 木探索（M3）

- 多数局ロックステップ: `collect()` が全局の木を降りて葉を集め、特徴量と合法手 ID を平らな配列で返す。
  Python が網を1回実行し、`apply()` が事前確率と価値を返す。局ごとに別スレッド、ロックなし、決定的。
- 「引き → 置く」の2層。引きの節点は種類で集約し、progressive widening を選べる。
- 節点と辺は添字で指す配列。辺16バイト。手をまたぐ木の再利用（実際の引きが子にない場合は作り直す）。
- 根の統計（訪問数・Q・事前確率）、探索数、時間制限、葉の束の大きさを外から変えられる。
- 対局基盤: seed で再現、先後入れ替え、同時局数の上限と木の置き場の使い回し。

## 9. 構成

```
data/tiles.json                 タイル定義
tools/gen_tiles.py              tiles_generated.h を作る
tools/gen_reference_traces.py   基準の棋譜を作る（carcassonne-research が要る）
include/ccarcassonne/           ヘッダだけのコア（tiles_generated.h、engine.h、…）
src/bindings.cpp                pybind11
python/ccarcassonne/            Python パッケージ
tests/                          pytest（tests/native/ は C++ の自己検査）
bench/                          マイクロベンチ
```

CMake を正とし、Python の拡張は同じ CMakeLists から作る（scikit-build-core）。C++17、`-O3`、
`CCARCASSONNE_NATIVE=ON` で `-march=native`（手元用）。

## 10. 性能目標（M1、1スレッド、native）

| 項目 | 目標 |
|---|---|
| `sizeof(State)` | ≤ 4,096 バイト |
| 乱択の対局（全合法手から一様、ミープルあり） | ≥ 200万手/秒（約2.8万局/秒） |
| 局面の複製 | ≤ 100 ns |

参考: carcassonne-research の Python 版は約350局/秒（乱択）。
