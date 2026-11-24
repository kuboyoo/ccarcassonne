# 木探索（設計）

網つきのモンテカルロ木探索。実装は M3（`docs/ROADMAP.md`）、`include/ccarcassonne/search.h`（ヘッダだけ）と
`src/bindings.cpp`。多数の対局を同時に進め、葉をまとめて Python の網へ渡す。
学習側の考え方は `dlcarcassonne/docs/DESIGN.md` §4。

## 1. 木の形

「置く → 引く」が交互に並ぶ。

```
決定節点 D（タイルを持っている。手番 p）
  └ 辺 e = 手（＝置いた直後の局面。確率節点を兼ねる。次の手番 1−p）
       └ 決定節点 D'（種類 t を引いた。手番 1−p）  … 種類ごとに最大24
```

- **辺が確率節点を兼ねる**（別の節点にしない）。辺は 手・事前確率・訪問数 N・価値の合計 W・最初の子・virtual loss・
  子の数・状態（評価待ち・終局）を持つ（24バイト）。
- 決定節点は 辺の範囲・訪問数・価値の合計・引いた種類・次の兄弟・virtual loss・評価待ち を持つ（24バイト）。
  確率節点の子は兄弟の連結リスト（後から足せる）。
- 節点と辺は添字で指す配列（slot ごとの置き場）。局面は節点に持たない。1回の探索ごとに根の局面を複製し（約30 ns）、
  手と引きを適用しながら降りる。
- 価値はすべて「その局面の手番側から見た値」（+1 勝ち、0 引き分け、−1 負け）。網の出力も両方の相で手番側から見た値。
  置いた直後の局面の手番は次に引く側 1−p なので、辺の W は 1−p から見た値の合計で、辺の Q（置く側 p から見た値）は −W/N。
  子の決定節点 D' も 1−p から見た値なので、辺と D' の間では符号を変えず、D と辺の間で反転する。
- 終局の値は最終得点から厳密に決める（その局面の手番側の得点が多ければ +1、同点 0、少なければ −1）。

## 2. 1回の探索

根は AWAIT_MOVE の局面（決定節点）。`set_root` の後の最初の `collect` で根を葉として網で評価し（方策と価値）、
`apply` で根の辺を作る（根の訪問数 1、これは探索数に数えない）。その後、1回の探索ごとに根から次をたどる。

1. 決定節点で辺を選ぶ: `Q + c_puct · P · sqrt(N_D) / (1 + N_e)` が最大の辺（同点は先の辺）。N_D は D の訪問数
   （D 自身の評価の1を含む）。未訪問の辺の Q は `Q_D − fpu_reduction`（Q_D = W_D/N_D、D の手番から見た値）。
   virtual loss（§3）は N に足し、置く側から見て負け（−1）として Q に混ぜる。
2. 手を適用する。
   - 終局なら、最終得点から厳密な値をすぐ戻す（網は要らない。辺に終局の印をつける）。
   - 辺が未訪問なら、**置いた直後の局面を葉として網の価値で評価**して戻す（方策は使わない）。
     1回の評価で、次の引きについて平均した価値が得られる。
   - 訪問済みなら、引きへ進む（3）。
3. 引き（progressive widening）: 置ける種類（`chance_outcomes`）から、**確率（残り枚数に比例）に従って1種類を標本**する。
   - その種類の子があれば `draw(type)` して降りる（1 へ）。
   - なく、子の数が `ceil(pw_c · N_e^pw_alpha)` 未満なら、子を作って引き、決定節点を葉として網の方策と価値で評価して戻す。
   - なく、上限に達していれば、既存の子の中から確率に比例して選び直して降りる。
4. 逆戻し: たどった節点と辺の N に1を足し、W に値を足す（辺から親の決定節点へ上がるときに符号を反転）。
   確率節点（辺）の値は、最初の置いた直後の評価と、その後に通った子の値の、訪問数での平均。
   したがって、終局でない辺と決定節点では「訪問数 = 子の訪問数の合計 + 1」（自分の評価の分）。終局の辺は子を持たない。

既定値: `c_puct = 1.5`、`fpu_reduction = 0.2`、`pw_c = 1`、`pw_alpha = 0.5`（dlsplendor の実績値から始め、直接対局で
決め直す）。

根の Dirichlet 雑音: `set_root` の `noise` が真なら、根の評価を `apply` するときに
`P' = (1 − ε)·P + ε·η`、`η ~ Dirichlet(α)`、`α = dirichlet_total_alpha / 合法手の数` にする（既定 `dirichlet_total_alpha = 10.83`、
`ε = dirichlet_epsilon = 0.25`。評価の対局では切る）。固定の α は持たない。ガンマ分布の標本は slot の乱数から
自前で作る（標準ライブラリの分布は実装依存なので使わない）。

乱数: slot ごとに `set_root` の seed から2本作る。探索の乱数（引きの標本・雑音）と、葉の `sym` の乱数を分けるので、
`random_sym` の有無で探索の木は変わらない（評価器が sym に依らなければ根の統計がビット一致）。

置けないタイルの捨ては探索の中では近似する（`docs/DESIGN.md` §5。`draw(type)` と `chance_outcomes`）。
実際の対局の進行は厳密。

比較実験のために後から足すもの（最初は作らない）: 確率節点の値を「子の値の確率での重み付け＋未展開の分は最初の評価」にする
逆戻し、全種類を一度に広げる方式、Gumbel の根、根の全合法手の一括評価。

## 3. 束ねた評価（collect / apply）

```python
session = cc.SearchSession(cc.SearchConfig(slots=256, leaf_batch=8, threads=8))
session.set_root(slot, game, simulations, noise, seed)     # 使う slot ごとに
while not session.all_done():
    batch = session.collect()             # 探索中の全 slot が木を降り、葉を集めて符号化する
    priors, values = 網(batch)             # Python。1回の forward
    finished = session.apply(priors, values)   # 葉を展開して逆戻しする。この apply で探索を終えた slot の一覧
    for slot in finished: ...              # 根の統計を読み、手を進め、set_root し直してよい
```

- `collect()` は探索中の slot ごとに最大 `leaf_batch` 個の葉を集める。集めている間、たどった経路（根を含む節点と辺）に
  virtual loss を1ずつ入れて葉が重ならないようにする。評価待ちの節点・辺に当たったら、その slot の収集をそこで止める。
  終局に着いた探索はその場で逆戻しして探索数に数える（葉は出さない）。始めた探索の数が `simulations` に届いたら止める。
- 返す束（dict、numpy）: 観測（`docs/OBSERVATION.md` の `encode` と同じ `tokens`・`coords`・`features`・`n_tokens`・
  `n_frontier`・`globals`。T は束の中の最大トークン数を `token_multiple` の倍数へ切り上げ）、`legal_ids` と
  `legal_offsets`（置いた直後の葉は空）、葉ごとの `phase`（uint8。AWAIT_DRAW = 置いた直後で価値だけ、AWAIT_MOVE = 方策と価値）、
  `sym`（uint8）、`slots`（int32、葉の slot 番号）。葉は slot の昇順、slot の中は集めた順。`random_sym` が真なら葉ごとに
  sym を乱択する（偽なら 0）。`legal_ids` は sym をかけた後の添字だが、並びはその葉の局面の `gen_moves` と同じ順。
  葉を出す slot がなければ空の束（B = 0、T = `token_multiple`）を返す。
- `apply(priors, values)`: `priors` は `legal_ids` と同じ並び・同じ長さの平らな float32（合法手の中で正規化済み、0 以上）、
  `values` は葉ごとの float32（[−1, 1]、その葉の局面の手番側から見た値）。`priors` の並びは辺（`gen_moves` の順）へそのまま
  対応する。形や値が不正なら `ValueError`。virtual loss を外し、葉を展開して逆戻しする。
  戻り値は「この apply で探索を終えた slot」の int32 配列（昇順）。終えた slot は次に `set_root` されるまで葉を出さない。
- 状態の約束: `collect` の後は `apply` を呼ぶまで `collect` と `set_root` を受けない（`RuntimeError`）。`apply` は直前の
  `collect` の束にだけ対応する。`set_root` していない slot・探索を終えた slot が混ざってよい。`all_done()` は探索中の slot が
  1つもないとき真。探索数の違う slot が混ざっても、終えた slot だけ手を進めて `set_root` し直しながら回せる。
- `collect` と `apply` は GIL を解放し、slot をスレッドに分ける（`threads`、0 は全コア。連続した区間に分ける）。各 slot は
  自分の木・乱数・作業領域だけを使うのでロックは要らず、結果はスレッド数・slot の割り当てに依らない（seed が同じなら
  根の統計がビット一致）。`leaf_batch` は virtual loss の入り方を変えるので結果を変える。
- slot の置き場（節点・辺の配列、葉の局面）は `set_root` のたびに空にして使い回す（容量は残す）。メモリは slot の数と探索数で
  決まり、局数に比例して増えない。手をまたぐ木の再利用はしない。
- 時間制限つきの探索は、Python が `collect` の合間に時計を見て打ち切る（エンジンに時計を持たせない）。

### 設定 `SearchConfig`

| 項目 | 既定 | 内容 |
|---|---|---|
| `slots` | 1 | 同時に進める局の数 |
| `leaf_batch` | 8 | slot ごとに1回の `collect` で集める葉の上限 |
| `threads` | 0 | スレッド数（0 は全コア） |
| `c_puct` | 1.5 | PUCT の定数 |
| `fpu_reduction` | 0.2 | 未訪問の辺の Q = Q_D − これ |
| `pw_c`, `pw_alpha` | 1.0, 0.5 | 引きの子の上限 `ceil(pw_c · N^pw_alpha)` |
| `dirichlet_total_alpha` | 10.83 | 根の雑音の濃度の合計（α = これ ÷ 合法手の数） |
| `dirichlet_epsilon` | 0.25 | 根の雑音の割合 |
| `random_sym` | True | 葉ごとに sym を乱択する |
| `token_multiple` | 32 | T をこの倍数へ切り上げる |

### 根の統計（slot ごと、numpy）

`root_moves(slot)`（uint32）・`root_visits(slot)`（int32）・`root_q(slot)`（float32）・`root_priors(slot)`（float32、
雑音を足す前の網の値）は、根の局面の `gen_moves`（＝ `legal_moves()`、＝ `encode` の `legal_ids`）と同じ順・同じ長さで、
訪問 0 の手も省かない。`root_q` は置く側（根の手番）から見た −W/N で、**訪問 0 の手は 0**（`root_visits` で区別する）。
`root_value(slot)`（探索後の W/N、根の手番から見た値）、`root_raw_value(slot)`（根の網の生の値）、`simulations(slot)`
（終えた探索数。根の訪問数の合計に等しい）。根を評価する前は配列が空。手の選択（温度など）は Python の仕事。

検証用に `check_tree(slot)` を持つ（§4 の不変条件を確かめ、崩れていれば `RuntimeError`）。

## 4. 検証

テスト用の決まった評価器（`tests/search_helpers.py`）: 一様な事前確率、価値は両方の相とも観測の `my_projected − opp_projected`
（今終局したときの得点差）から `tanh(差 / 10)`。sym に依らない。

- 小さな終盤（山札の残り 0〜2、捨てが起きない局面）の探索が、探索数を増やすと、テスト側の素朴な全探索（期待値つきの
  最大最小、引きは厳密な確率）の最善手に一致し、根の値が近づく。
- 不変条件: 終局でない辺と節点は「訪問数 = 子の訪問数の合計 + 1」、virtual loss が `apply` の後に残らない、価値が
  [−1, 1] に収まる、根の訪問数の合計 = 探索数。
- 符号: 最後の1手で勝ちが決まる局面で勝つ手の Q が +1 に近く訪問が集まる。2手先の終局で相手番の節点の符号も確かめる。
- 決定性: 同じ seed なら、スレッド数・slot の割り当てを変えても根の統計がビット一致。
- `root_moves` が `legal_moves()` と完全一致。sym つきの葉で `legal_ids` が `gen_moves` の順で、`priors` が辺へ正しく対応する。
- `random_sym` の有無で根の訪問数が同じ。雑音を切ると根の事前確率が評価器の値と一致し、入れると訪問が変わる。
- slot ごとの完了: 探索数の違う slot・未設定の slot が混ざっても、終えた slot を `set_root` し直しながら正しく回る。
- 葉の束の大きさ 1 と 32 で、探索数が同じなら最善手の一致率が高く、決まった評価器での直接対局で強さが大きく変わらない。
- 探索の強さ: 決まった評価器＋200探索が、貪欲法（meeple_cost=0）に明確に勝ち越す。
- サニタイザ（ASan/UBSan、TSan）で多数局・多スレッドの反復を回す（`tests/native/selfcheck.cpp`）。
- メモリ: 多数局を続けて打っても RSS が増え続けない。

## 5. 性能の目安

決まった評価器（網なし）で、`collect` ＋ `apply` が 8 スレッドで 10万 探索/秒以上（葉の符号化を含む）。
網の推論（5万 行/秒級）より十分速いこと。実測で決め直す。
