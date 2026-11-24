# UCP: Universal Carcassonne Protocol（案 0.1）

カルカソンヌの AI エンジンと、GUI・対局管理プログラムの間の通信の決まり。Splendor の USI（`usi` リポジトリ）と同じ役割で、
同じ設計原則に従う。あわせて、手の表記・局面の表記（CPN）・棋譜の形式（`.kifu`）を定める。実装は M5（`docs/ROADMAP.md`）。

「案」の間は自由に変える。実装して GUI とつないだ時点で 1.0 とし、以後は版を上げて変更履歴を残す。

## 1. 設計原則

1. **テキスト**: 標準入出力の 7-bit ASCII。1行1コマンド、改行 `\n` で終わる。
2. **エンジンは状態を持たない前提**: 毎回 `position` で局面を受け取る。
3. **内部表現に依存しない**: 手は人が読める文字列で表す。エンジン内部の packed 整数、方策の添字、種類番号（0〜23）を
   通信や棋譜に使わない。
4. **正本は対局管理側**: 合法性の最終判定と、タイルを引くこと（乱数）は管理側が行う。エンジンの `bestmove` は提案。
5. **拡張**: エンジン固有の設定は `option` で渡す。

対象は基本セット72枚・2人対戦（`docs/RULES.md`）。プレイヤーは `0`（先手）と `1`（後手）。

## 2. 表記

### 2.1 座標と向き

- マス: `x,y`（整数。開始タイルが `0,0`、x は東が正、y は北が正）。
- 回転: `0`〜`3`（基準の向きから時計回りに90度を何回か）。
- 辺: `N` `E` `S` `W`。
- 半辺（草原の位置。辺を2つに分けたもの、北辺の西半分から時計回り）:
  `NNW` `NNE` `ENE` `ESE` `SSE` `SSW` `WSW` `WNW`。

### 2.2 タイルの種類

公式ルールブックの一覧と同じ `A`〜`X` の1文字。基準の向き（回転0）は `data/tiles.json` の定義。

| 記号 | 枚数 | エンジンの id | 記号 | 枚数 | エンジンの id |
|---|---|---|---|---|---|
| A | 2 | chapel_with_road | M | 2 | city_diagonal_top_right_shield |
| B | 4 | chapel | N | 3 | city_diagonal_top_right |
| C | 1 | full_city_with_shield | O | 2 | city_diagonal_top_left_shield_road |
| D | 4 | city_top_straight_road（開始タイル） | P | 3 | city_diagonal_top_left_road |
| E | 5 | city_top | Q | 1 | city_bottom_grass_shield |
| F | 2 | city_narrow_shield | R | 3 | city_bottom_grass |
| G | 1 | city_narrow | S | 2 | city_bottom_road_shield |
| H | 3 | city_left_right | T | 1 | city_bottom_road |
| I | 2 | city_top_right | U | 8 | straight_road |
| J | 3 | city_top_road_bend_right | V | 9 | bent_road |
| K | 3 | city_top_road_bend_left | W | 4 | three_split_road |
| L | 3 | city_top_crossroads | X | 1 | crossroads |

（J と K の割り当ては、実装のときに印刷版ルールブックの図と目で照合する。）

### 2.3 手

```
<手>      ::= <x> "," <y> "@" <回転> [ "+" <ミープル> ]
<ミープル> ::= "C" <辺> | "R" <辺> | "F" <半辺> | "M"
```

- `C` 都市、`R` 道、`F` 草原、`M` 修道院。位置は、置いた後（回転後）の向きで、その地物が接する辺・半辺。
- 例: `1,0@2`（(1,0) に2回まわして置き、ミープルは置かない）、`1,0@2+RW`（西辺の道に置く）、`0,-1@0+FSSE`、`2,3@1+M`。
- **正準形**: 回転は同じ形になるもののうち最小。ミープルの位置は、その地物が接する辺・半辺のうち最初のもの
  （辺は N,E,S,W の順、半辺は NNW から時計回りの順）。エンジンと棋譜は正準形だけを出す。
- **受理する範囲**: 入力は、同じ形になる別の回転と、同じ地物を指す別の辺・半辺も受け付けて正準形へ直す。
  種類の文字（C/R/F）が実際の地物と合わなければ不正。

### 2.4 引き

- `<種類>` の1文字が「そのタイルを引いて手に持った」こと、`x<種類>` が「置けないので捨てた」ことを表す。
- 1手番の列は `{x<種類>} <種類>:<手>`。例: `xC V:1,0@2+RW`（C を捨て、V を引いて置いた）。
- 正準形: 1手番の中で続けて捨てたタイルは、種類の記号の昇順に書く（捨てた順は局面に影響しない）。
- 山札に置けるタイルが1枚も残らずに終局したときの残りの捨ては書かない（終局処理に含まれる）。

## 3. 局面の表記（CPN: Carcassonne Position Notation）

```
<置いたタイル> / <得点> / <手番> / <手持ち> / <捨て札>
```

| 欄 | 書式 | 例 |
|---|---|---|
| 置いたタイル | `<種類><x>,<y>@<回転>[+<ミープル><持ち主>]` を `;` で区切る。置いた順 | `D0,0@0;V1,0@2+RW0;E0,1@2` |
| 得点 | `<先手>,<後手>` | `12,8` |
| 手番 | `0` か `1` | `1` |
| 手持ち | 種類の1文字。引く前なら `-`、終局なら `#` | `U` |
| 捨て札 | 種類の文字の列（なければ `-`） | `C` |

- 山札の残り枚数は「72 −（置いたタイル＋手持ち＋捨て札）」を種類ごとに数えて求める。手持ちのミープルは 7 − 盤上の数。
- 盤上のミープルは、いま盤に残っているものだけを書く（得点して戻ったものは書かない）。
- 初期局面: `D0,0@0 / 0,0 / 0 / - / -`。
- CPN は公開情報だけで局面を完全に決める（山札の並びは誰も知らない）。

## 4. コマンド

### GUI → エンジン

| コマンド | 意味 |
|---|---|
| `ucp` | 開始。エンジンは `id` と `option` を返し、`ucpok` で終える |
| `isready` | 準備の確認（網の読み込み、推論エンジンの作成など。分単位かかりうる）。`readyok` までは時間制限なし。その間 `info string` で進捗を流してよい |
| `setoption name <名前> value <値>` | 設定 |
| `ucpnewgame` | 新しい対局 |
| `position startpos [moves <列>]` | 初期局面からの手順（§2.4 の列。最後が `<種類>` だけなら「引いて手に持っている」） |
| `position cpn <CPN> [moves <列>]` | 任意の局面から |
| `go [simulations <n>] [movetime <ms>] [time0 <ms> time1 <ms> inc <ms>]` | 思考開始。手持ちがある局面でだけ有効。`movetime` は通信と後処理を含む上限で、エンジンは余裕を引いて止める。時間と探索数を両方指定したら先に達した方で止める |
| `stop` | 思考を打ち切って `bestmove` を返す（評価中の葉の束1つぶん以内に応答する） |
| `legalmoves` | 現局面の全合法手を正準形で返す（検証・GUI 用） |
| `quit` | 終了 |

### エンジン → GUI

| コマンド | 意味 |
|---|---|
| `id name <名前>` / `id author <作者>` | 識別 |
| `option name <名前> type <型> default <値> [min <値> max <値>]` | 設定できる項目 |
| `ucpok` / `readyok` | 応答 |
| `info ...` | 思考の途中経過（下） |
| `bestmove <手>` | 選んだ手。指せないとき（誤りの応答）は `bestmove none` |
| `legalmoves <手> <手> ...` | `legalmoves` への応答 |

### info

```
info simulations <n> nps <n> time <ms> winrate <0〜1> scorediff <点> pv <手> [<種類>:<手> ...]
info multipv <順位> move <手> visits <n> winrate <0〜1> prior <0〜1>
info solved <win|loss|prob <0〜1>>          # 終盤の読み切りが解けたとき
```

- `winrate` は手番側から見た「勝つ確率＋引き分けの確率の半分」、`scorediff` は予想の最終得点差（自分−相手）。
- `pv` の2手目以降は、引きを仮定した種類つきで書く。
- `info string <文>` は自由文（進捗・診断）。
- `multipv` の本数は `setoption name MultiPV` で決める。`info` は毎秒10行までとし、`bestmove` の直前に最終の `info` を必ず1回出す。
- 誤り: 不正な `position`、手持ちがない局面や終局での `go` には `info string error <理由>` を返し、`go` には続けて
  `bestmove none` を返す（黙って無視しない）。

標準の `option`: `MultiPV`（既定1）、`Seed`（同じ局面・同じ探索数で結果を再現する。推論で対称を乱択するため必要）、
`MaxSimulations`（時間制でも超えない探索数の上限）。

### 流れ

```
> ucp
< id name dlcarcassonne ...
< ucpok
> isready
< readyok
> ucpnewgame
> position startpos moves V:1,0@2+RW E:0,1@2 xC U
> go simulations 800
< info simulations 800 nps 41000 time 20 winrate 0.57 scorediff 3.1 pv 2,0@1+RE
< bestmove 2,0@1+RE
```

タイルを引くのは管理側。エンジンは引いた結果を `position` で受け取る。相手の手番や引きを待つ間の先読み（ponder）は予約。

## 5. 棋譜（Carcassonne KIFU v1.0、拡張子 `.kifu`）

対局の記録・共有・再生に使うテキスト形式。実績のある Splendor KIFU v1.2（`usi/docs/USI.md` §10）の構成をそのまま移した。
参照実装は ccarcassonne の Python binding（`build_kifu_text` / `parse_kifu_text`）。

### 5.1 構成

ヘッダ、空行、局面、空行、着手、空行、結果の順に並べる。

```
Format: Carcassonne KIFU v1.0
Players: 2
Player0: Human
Player1: dlcarcassonne h256-it30 (800 sims)
Date: 2026-11-24T12:00:00+09:00
Seed: 12345
Rules: base72

Position: startpos

1. P0 V:1,0@2+RW [8123]
2. P1 E:0,1@2 [351] # winrate=0.53 nodes=800
3. P0 xC U:2,0@1+RE
…
71. P0 B:-3,2@0+M

Result: P0_WIN
FinalScores: P0=87 P1=74
TotalMoves: 71
```

### 5.2 ヘッダ

`キー: 値` の形式。出力時は次の順に並べ、それ以外のキーはその後に続ける。読み手は知らないキーを無視する。

| キー | 必須 | 内容 |
|---|---|---|
| `Format` | 必須 | `Carcassonne KIFU v1.0` |
| `Players` | 必須 | `2` |
| `Player0` / `Player1` | 推奨 | 対局者名。AI ならモデル名と探索設定 |
| `Date` | 推奨 | ISO 8601（タイムゾーン付き） |
| `Event` / `Round` | 任意 | 大会名・回戦 |
| `Seed` | 任意 | 引きの乱数の種（64bit の整数）。引いたタイルは着手に書いてあるので再生には使わない由来の記録 |
| `Rules` | 推奨 | `base72`（基本セット72枚・2人） |
| `TimeControl` | 任意 | `<初期秒>+<加算秒>/<上限秒>`（上限なしは `<初期秒>+<加算秒>`）または `<秒>s/move`。省略時は持ち時間なし |

追加キーの例: `Source`（外部サイトの対局なら URL と相手の AI の版）、`SourceSHA256`、`Validation`。

### 5.3 局面

`Position: ` に続けて開始局面を書く。`startpos` か CPN（§3）。

### 5.4 着手

```
<手数>. P<player> {x<種類>} <種類>:<手> [<ms>] # <comment>
```

| 部分 | 内容 |
|---|---|
| `<手数>` | 1 から始まる通し番号（置いたタイルの数。捨ては数えない） |
| `P<player>` | 置いたプレイヤー |
| `x<種類>` | 任意、0個以上。この手番で置けずに捨てたタイル（§2.4。続けて捨てたときは記号の昇順） |
| `<種類>:<手>` | 引いたタイルと、§2.3 の正準形の手 |
| `[<ms>]` | 任意。その決定のために時計から差し引いた時間（ミリ秒）。人間なら手番が回ってきた時点から、エンジンなら `go` を受けた時点から |
| `# <comment>` | 任意。空白区切りの `key=value` を並べる |

コメントで使う注釈: `winrate=<v>`、`scorediff=<点>`、`nodes=<n>`（§4 の `info` と同じ意味）、`solved=<win|loss|確率>`。
行頭が `#` の行はコメントとして無視する。

持ち時間の数え方は Splendor KIFU と同じ（時計は自分の手番の間だけ減り、手番の終わりに加算秒を足して上限で切る。
0 になったら負け。残り時間は `TimeControl` と `[<ms>]` から再計算できるので書かない）。

### 5.5 結果

| 行 | 内容 |
|---|---|
| `Result:` | `P0_WIN`、`P1_WIN`、`DRAW`、`ONGOING`（未終局）。時間切れは `TIME`、投了は `RESIGN` を続ける（例: `Result: P1_WIN TIME`） |
| `FinalScores:` | `P0=<点> P1=<点>`。終局した対局では終局時の加点を含む。時間切れ・投了・未終局では、その時点の確定した得点 |
| `TotalMoves:` | 置いたタイルの数（開始タイルを除く） |

時間切れ・投了の棋譜は、確定していない手を書かない。投了は GUI が人の操作として記録する（エンジンは返さない）。

### 5.6 学習用の棋譜の束との相互変換

学習用の棋譜の束（numpy の配列、`docs/OBSERVATION.md`）との相互変換の対象は **seed、引きと捨て、手、最終得点**で、
この範囲は往復で一致する。名前・日付・時間・コメントは束にはなく、探索の出力（訪問数など）は KIFU にはない。
変換できるのは `Position: startpos` で終局まで打った局だけ。

## 6. 実装と検証（M5）

- 表記の読み書き（手・引き・CPN ⇔ エンジンの局面）は ccarcassonne の C++ に置く（Python binding つき。GUI やブラウザ版からも使える）。
  CPN から局面を作る経路（置いたタイルを順に置き直し、ミープルと得点を設定する）を足す。
- 種類の記号 A〜X と種類番号の対応、束 ⇔ KIFU の変換も ccarcassonne の Python binding に置く（学習側は呼ぶだけ）。
- UCP を話すエンジンのプロセス（網と探索を使う）は dlcarcassonne に置く。網なしの貪欲法と乱択のエンジンも用意し、対局管理側の検証に使う。
- 検証: 全合法手の正準形の基準データ（乱択の対局の毎手。ccarcassonne から生成）、文字列 ⇔ packed 整数の往復、受理する範囲の
  別表記が正準形へ直ること、CPN の往復で局面（合法手・得点・残り枚数）が一致、KIFU の往復と KIFU ⇔ 学習用の束の往復、
  対局例 `examples/sample_game.kifu` の生成（手で編集しない）、
  貪欲法のエンジン同士を UCP 経由で1局打って棋譜が再生できること。

## 7. 予約（今は決めない）

3人以上・拡張セット、先読み（ponder）、持ち時間の詳細、観戦用の通知、`eval`（引く前の局面でも `winrate` と `scorediff` だけを返す。形勢表示用）。
