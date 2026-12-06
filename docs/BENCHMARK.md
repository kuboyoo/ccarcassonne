# carcassonne-research との速さの比較

`docs/ROADMAP.md`「効果測定」の 1（エンジン単体）と 2（探索）を測った記録。3（学習の1サイクル）は学習側（dlcarcassonne）の
実測を「5. 学習の1サイクル」に載せた。計測のコードは `bench/bench_compare.cpp`（C++）と `bench/compare_research.py`（Python。先方の
リポジトリを読むだけ）。

後半の「終盤の読み切り（M4）」は、読み切りの計測と直接対局の記録。

**倍率は同じ実行の中の値どうしの比だけ**を書く。速さの比と強さの比は別物で、ここには強さの比は書かない（下の「算法の違い」）。

## 測定条件

| 項目 | 値 |
|---|---|
| 日付 | 2026-11-25 01:03〜01:18（JST） |
| CPU | AMD Ryzen 9 7900X（12コア・24論理CPU。論理CPU n と n+12 が同じ物理コア） |
| コンパイラ | g++ 15.2.0。C++ のベンチは `-O3 -march=native`（`build/`）、Python binding は portable の `-O3`（`pip install`） |
| Python | 3.12.1、numba 0.68.1、numpy 2.5.5（作業用の venv に先方の requirements.txt とこちらの `ccarcassonne` を入れた） |
| こちら | ccarcassonne `3ad90f9`（＋この記録で足した `bench/`） |
| 先方 | carcassonne-research `8d4150e`（読むだけ。Numba のキャッシュは `NUMBA_CACHE_DIR` で作業用の場所へ。初回コンパイルはウォームアップで済ませてから測る） |
| 負荷平均 | 3.4〜4.6（1コア・4コアの計測）、6〜11（全コアの計測の後半・自己対戦の見積もり・M1 との比較）。学習側の事前学習（GPU、CPU を約1〜3コア）とほかのセッションが並行して動いていた |
| 固定 | 1コアは `taskset -c 4`、4コアは `taskset -c 2-5`（別々の物理コア）、全コアは固定なし（24） |
| 回数 | 各項目を同じ実行の中で交互に3回以上（エンジン単体は5回）測り、中央値 |

## 1. エンジン単体（1コア）

### 乱択の対局

乱択の方針が2通りある。先方の Python 版の `RandomAgent` とこちらの `random_move` は **全合法手から一様**。先方の Numba 版の
`rollout`/`random_move` は **配置を一様に選び、手持ちがあれば確率 0.3 でミープル（置き場所は置ける断片から一様）**。
こちらも同じ方針を `bench_compare` で測った（全合法手から一様だとミープルを早く使い切り、合法手が少ない局面が増えるので速く出る）。

| 実装 | 方針 | 局/秒 | 手/秒 |
|---|---|---|---|
| 先方 Python 版（`State` ＋ `RandomAgent`） | 全合法手から一様 | 347 | 約2.5万 |
| 先方 Numba 版（Python から1局ずつ: 山札の並べ替え・`new_game`・`rollout`） | ミープル 0.3 | 5,399 | 約38万 |
| 先方 Numba 版（Numba の中のループ: 初期局面の複製・山札の引き直し・`rollout`） | ミープル 0.3 | 6,042 | 42.9万 |
| こちら Python binding（`legal_moves` → `apply_trusted`） | 全合法手から一様 | 10,797 | 約77万 |
| こちら C++（`bench_compare`） | 全合法手から一様 | 35,824 | 254万 |
| こちら C++（`bench_compare`） | ミープル 0.3 | 23,531 | 167万 |

- 同じ方針どうし: こちらの C++ は先方の Numba 版（Numba の中のループ）の **3.9倍**（ミープル 0.3）。
  こちらの Python binding は先方の Python 版の **31倍**、こちらの C++ は先方の Python 版の **103倍**（全合法手から一様）。
- 1局は両方とも71手（捨てがなければ）。

### 局面の複製・合法手生成・局面のメモリ

| 項目 | 先方 Python 版 | 先方 Numba 版 | こちら Python binding | こちら C++ |
|---|---|---|---|---|
| 複製（35手目の局面） | 16.5 µs（`State.copy()`） | 5.24 µs（Python から `copy_state`）、5.90 µs（Numba の中で `copy_into`） | 0.248 µs（`Game.copy()`） | 36 ns（`bench_playout`） |
| 合法手生成（全合法手、ミープル 0.3 の乱択の対局の全局面の平均） | 64.9 µs（74.8手） | 3.86 µs（75.8手※） | 0.74 µs（72.1手） | 0.397 µs（75.8手） |
| 局面のメモリ | 65,666 バイト（35手目、`sys.getsizeof` の再帰の合計、共有のタイル表を除く） | 55,846 バイト（配列12本の合計。うち盤 145×145 の int16 が 42,050） | — | 3,722 バイト（`sizeof(State)`） |

- 先方の Numba 版には全合法手を返す関数がない（探索は配置とミープルを2段で広げる）。`gen_placements` で配置を出し、
  配置ごとに `piece_free` で置ける断片を数える関数を計測用に組んだ（※ 76.1手）。生成あり／なしで同じ対局を打った差を局面の数で割った。
  こちらの C++ も同じ差のとり方。Python の2つは局面を集めてから直接測った。各実装で局面は別の乱択の対局だが、方針が同じで
  1局面あたりの合法手の数はほぼ同じ（72〜76）。
- この節の値は占有の判定の修正（2026-12-06、`docs/RULES.md`「占有の判定」）の前のもの。修正で先方と合法手の集合がわずかに
  違う（こちらは規則では置けない手を除く。乱択の対局で全合法手の約 0.002%）。修正後の `gen_moves` は決まった局面で約1割遅い（`docs/DESIGN.md` §10）。
- 同じ実行の中の比: 合法手生成はこちらの C++ が先方の Numba 版の **9.7倍**、こちらの Python binding が先方の Python 版の **88倍**。
  複製は Numba の中どうしで **約160倍**（5.90 µs と 36 ns。36 ns は直後の `bench_playout` の値）、メモリは **15倍** 小さい。

## 2. 探索

先方は `FastMCTSAgent`（決定化 MCTS。1手を「配置 → ミープル」の2段の木にし、未訪問の手を一度ずつ試す。山札は木ごとに1つの
並びに固定）、こちらは `SearchSession`（決まった評価器、網なし。`tests/search_helpers.py` と同じ一様な事前確率と
tanh(得点差/10)）。局面は 10・30・50 手目を同数（先方は Python 版の貪欲法で進めた12局面、こちらも貪欲法で進めた局面）。
2,000回/手（先方の自己対戦ループと同じ）。

**葉の評価の重さが違う**: 先方の depth=0 は線形評価（特徴量を数えて内積）だけ、depth=10 は評価の前にミープル 0.3 の乱択を10手進める。
こちらは葉ごとに観測の符号化（トークン列、`docs/OBSERVATION.md`）をして束で numpy の評価器に渡す（網の推論の代わり。
網を入れるとここに GPU の推論が加わる）。

| 構成 | 1コア | 4コア | 全コア（24） |
|---|---|---|---|
| 先方 sims=2000, eval=champion, depth=0（線形評価だけ） | 7.03万 探索/秒（28.4 ms/手） | 25.7万（4プロセス） | 83.8万（24プロセス） |
| 先方 sims=2000, eval=champion, depth=10（自己対戦ループの設定） | 2.66万（75.1 ms/手） | 9.52万 | 33.0万 |
| 先方 sims=12000, eval=champion, depth=10（README の最強の対局コマンド） | 2.32万（518 ms/手） | — | — |
| こちら Python（`collect` → numpy → `apply`）、64 slot | 14.2万 | 27.3万（4スレッド） | 18.1万（24スレッド） |
| こちら Python、256 slot（別の実行） | — | 25.7万（同じ実行の先方 depth=0 は 27.4万） | 43.0万（同じ実行の先方 depth=0 は 81.5万、depth=10 は 33.0万） |
| こちら Python、1 slot（1局面ずつ。1手の時間） | 10.2万（19.6 ms/手） | 12.3万（16.3 ms/手） | 11.9万（16.8 ms/手） |
| こちら C++（`bench_search`、256 slot） | 11.3万 | 24.9万 | 35.8万 |

- 同じ実行の中の比（こちら 64 slot ／ 先方）: 1コアで depth=0 の **2.0倍**・depth=10 の **5.3倍**、4コアで depth=0 の **1.06倍**・
  depth=10 の **2.9倍**。全コアは 256 slot で depth=0 の **0.53倍**・depth=10 の **1.30倍**。
- 先方はプロセス並列（局ごとに別のプロセス）でコア数にほぼ比例して伸びる（1→4コアで3.6倍、→24で12倍）。こちらは1→4スレッドで
  1.9倍、24スレッドでは 64 slot だと4スレッドより遅い。`collect`/`apply` の合間の Python と numpy の評価器、束の配列の確保と
  ゼロ埋めが1スレッドで回るため（`docs/SEARCH.md` §5）。網を入れると、この合間は GPU の推論と重なる設計なので、網なしの
  全コアの数字はこちらの使い方の上限ではない。多コアでの伸びは M4 の高速化の候補。
- 1手の時間（1局面ずつ）は、こちらが先方の depth=0 より短い（19.6 ms と 28.4 ms、1コア）。

## 3. 先方の1試行の自己対戦部分の見積もり（4コア）

先方の自己対戦ループ（`selfplay_loop.Config` の既定: 200局、2,000回/手、depth=10、eval=チャンピオン、選び直しなし、
`selfplay.generate` を4プロセス）を8局だけ回し、200局へ比例で伸ばした。

| 項目 | 値（3回の中央値） |
|---|---|
| 先方 8局（4プロセス） | 10.9 秒（568局面） → **200局で約4.5分** |
| 参考: こちら 200局を同時に（2,000探索/手、決まった評価器・網なし、4スレッド、最多訪問の手） | 99.3 秒（14,186手） |

- 先方の README の「4コアで1試行あたり約40分」のうち、自己対戦は約4.5分。残りの約35分は学習と判定の対局（逐次検定で最大800局）で、
  ここでは測っていない。
- こちらの行は網なしの探索の時間で、学習の1サイクルの見積もりではない（網の推論が加わり、評価器が違う）。

## 4. 算法の違い（速さの比と強さの比を混ぜない）

- 先方: 線形評価関数（＋最強設定では評価前に10手のロールアウト）、決定化 MCTS（木ごとに山札を固定）、CPU のプロセス並列。
- こちら: 網（方策と価値）を GPU で束ねて推論する前提の木探索（辺が確率節点を兼ねる、PUCT）。ここでの探索は網の代わりに
  決まった評価器を使った。探索の速さは「葉を符号化して評価器へ渡すまで」の速さで、強さは網しだい。
- したがって、上の倍率は「同じ探索回数をこなす速さ」の比で、強さの比ではない。強さは学習側の直接対局で比べる。

## 5. 学習の1サイクル（こちらの構成。dlcarcassonne の実測、2026-11-25）

学習側の自己対戦ループでの値。GPU は RTX 5070 Ti 単独、推論は TensorRT（fp16）、探索は8スレッド、網は断りがなければ Transformer（h128・4層）。
先方の値（§3）とは日も実行も算法も違うので、**並べるだけで倍率は書かない**（冒頭の決まり）。

### 先方の1試行と同じ量の自己対戦

| 項目 | 値 |
|---|---|
| こちら: 自己対戦 200局・全手 2,000 探索（playout cap なし、根の全展開、200 slot、網つき） | **255 秒**（14,193 手、11.1 万 探索/秒、1 round 1,592 行） |
| 参考: 先方 200局・2,000回/手（線形評価＋10手のロールアウト、4プロセス。§3 の見積もり） | 約4.5分（約270 秒） |
| 参考: こちら 同じ量を決まった評価器・網なし・4スレッドで（§3） | 99.3 秒 |

- 同じ局数・同じ探索回数の自己対戦は、網の推論を含めても先方の4コアの線形評価とほぼ同じ時間で終わる。葉の評価が
  線形評価から網（GPU）に替わった分を、エンジンと探索の速さと推論の束ね方で吸収した形になる。
- 先方の1試行の残り（学習と判定の対局。README の約40分のうち約35分）は測っていないので、1試行全体の比は出せない。

### こちらの既定の1反復（反復46）

自己対戦 2,000局（全探索 200 を手の25%、速い手 50、根の全展開）→ 学習 → 定点の相手との対局。昇格の判定は置かない。

| 項目 | 値 |
|---|---|
| 収集（2,000局） | 159 秒（12.6 局/秒） |
| TensorRT の engine の作成 | 39 秒 |
| 学習（800 step × 束 1024） | 約123 秒 |
| 公式の貪欲法と 200局 | 13 秒 |
| 合計 | **約333 秒** |
| 1時間あたり | 約21,600 局、新しい学習局面 約76万 |

- 参考: TensorRT の前（PyTorch bf16）は収集が 380〜410 秒、合計 約535 秒。

### 大きい網での1反復（h256・6層・8ヘッド、run2 の最初の反復、2026-11-26）

自己対戦の量は上と同じ。速い手も価値と方策（Q）の教師にするので、窓の局面数は約2.3倍（56万 → 128万）になる。エンジンは 609a851。

| 項目 | 値 |
|---|---|
| 収集（2,000局） | 334 秒（6.0 局/秒） |
| TensorRT の engine の作成 | 38 秒 |
| 学習（800 step × 束 1024） | 243 秒 |
| 公式の貪欲法と 200局 | 28 秒 |
| 合計 | **643 秒** |

- 終盤の厳密な教師（残り3枚以下の局面を `solve_batch` で読み切る。勝つ確率だけ、節点の上限 200万、1局あたり約4局面）を
  入れると、収集は 357 秒（+8〜23 秒）、1反復は約670〜680 秒。1局ごとに呼ぶと重い局面を解く間に探索が止まり 476 秒まで
  延びたので、250局ぶんをまとめて全コアで解く。
- 網の推論が約1.9倍遅くなる分だけ収集が延びる。同じ時間の直接対局（h256 の 1700 探索 対 h128 の 3200 探索、400局）は
  0.529 ± 0.023 で、時間をそろえても大きい網が五分以上。gen1518 には 3200 探索・600局で 0.886 ± 0.013。
- 先方は1試行（約40分）で 200局。こちらは同じ40分で約7反復・約14,000局を作って学習する。ただし1手の探索数が違う
  （先方は全手 2,000、こちらは 200 と 50）ので、局数の比は「学習の速さ」の比ではない。強さの比較は学習側の直接対局による
  （先方の最強設定 gen1518 に、こちらの反復20の網が 3200 探索・600局で 0.842 ± 0.014。dlcarcassonne `docs/EXPERIMENTS.md`）。

## 6. 未測定

| 項目 | 状態 |
|---|---|
| 先方の1試行の学習・判定の時間 | 未測定（自己対戦部分だけ見積もった） |
| 静かな機械（負荷平均 4 未満）での §1〜§3 | 未測定（学習側が並行して動いていた） |

## 生の出力

計測のコマンドは作業用の `run_all.sh`（`bench_compare`・`bench_playout`・`bench_search` と `bench/compare_research.py` の
engine・search・selfplay を順に）。256 slot の探索、M1 との比較、`bench_playout` の全出力は続けて別に回した。

```text
2026-11-25T01:03:26+09:00
ccarcassonne 3ad90f9 (+ 作業中の bench/), carcassonne-research 8d4150e
モデル名:                            AMD Ryzen 9 7900X 12-Core Processor
24
g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
Python 3.12.1
numba 0.68.1 numpy 2.5.5

===== C++: bench_playout (M1 978ebbc vs HEAD) と bench_compare を交互に5回、CPU 4 =====
[uptime]  01:03:26 up  2:21,  1 user,  load average: 4.03, 4.99, 11.67
-- round 1
M1:   random playout: 2390715 moves/s, 33681 games/s (71.0 moves/game, checksum 23895)
HEAD: random playout: 2057141 moves/s, 28982 games/s (71.0 moves/game, checksum 20048)
random playout (uniform over all legal moves): 2015759 moves/s, 28399 games/s (71.0 moves/game, checksum 11933)
random playout (research policy, meeple 0.3): 1351720 moves/s, 19043 games/s (71.0 moves/game, checksum 11274)
gen_moves over random-game positions (meeple 0.3): 454.5 ns/call, 75.8 moves/position (1419583 positions)
-- round 2
M1:   random playout: 2066955 moves/s, 29120 games/s (71.0 moves/game, checksum 20423)
HEAD: random playout: 1998734 moves/s, 28159 games/s (71.0 moves/game, checksum 19416)
random playout (uniform over all legal moves): 2542810 moves/s, 35824 games/s (71.0 moves/game, checksum 14332)
random playout (research policy, meeple 0.3): 1670596 moves/s, 23536 games/s (71.0 moves/game, checksum 13175)
gen_moves over random-game positions (meeple 0.3): 395.3 ns/call, 75.8 moves/position (1419583 positions)
-- round 3
M1:   random playout: 2642475 moves/s, 37228 games/s (71.0 moves/game, checksum 26156)
HEAD: random playout: 2519555 moves/s, 35497 games/s (71.0 moves/game, checksum 24660)
random playout (uniform over all legal moves): 2545236 moves/s, 35858 games/s (71.0 moves/game, checksum 14307)
random playout (research policy, meeple 0.3): 1669123 moves/s, 23515 games/s (71.0 moves/game, checksum 13175)
gen_moves over random-game positions (meeple 0.3): 397.4 ns/call, 75.8 moves/position (1419583 positions)
-- round 4
M1:   random playout: 2642152 moves/s, 37224 games/s (71.0 moves/game, checksum 26156)
HEAD: random playout: 2206034 moves/s, 31080 games/s (71.0 moves/game, checksum 21937)
random playout (uniform over all legal moves): 2192776 moves/s, 30893 games/s (71.0 moves/game, checksum 13417)
random playout (research policy, meeple 0.3): 1674983 moves/s, 23598 games/s (71.0 moves/game, checksum 13227)
gen_moves over random-game positions (meeple 0.3): 566.9 ns/call, 75.8 moves/position (1419583 positions)
-- round 5
M1:   random playout: 2075121 moves/s, 29235 games/s (71.0 moves/game, checksum 20639)
HEAD: random playout: 2302068 moves/s, 32432 games/s (71.0 moves/game, checksum 23139)
random playout (uniform over all legal moves): 2542930 moves/s, 35826 games/s (71.0 moves/game, checksum 14332)
random playout (research policy, meeple 0.3): 1670250 moves/s, 23531 games/s (71.0 moves/game, checksum 13175)
gen_moves over random-game positions (meeple 0.3): 390.9 ns/call, 75.8 moves/position (1419583 positions)
[uptime]  01:04:37 up  2:22,  1 user,  load average: 3.80, 4.76, 11.10

===== Python: エンジン単体（1コア、CPU 4） =====
[uptime]  01:04:37 up  2:22,  1 user,  load average: 3.80, 4.76, 11.10
part=engine args={'part': 'engine', 'research': '../carcassonne-research', 'reps': 5, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 1, 'workers': 1, 'games': 8}
research python plies/game (1 game): 71
rep 0 done
rep 1 done
rep 2 done
rep 3 done
rep 4 done
throughput (median of reps)
  research python random (uniform over legal moves) games/s: median 346.84   [343.123, 351.775, 315.172, 346.84, 346.942]
  research numba rollout from python (shuffle+new_game+rollout, meeple 0.3) games/s: median 5399.44   [5543.09, 4874.49, 5080.17, 5459.1, 5399.44]
  research numba rollout loop inside numba (meeple 0.3) games/s: median 6041.91   [6073.56, 4810.94, 6092.41, 6041.91, 6032.74]
  research numba rollout loop inside numba (meeple 0.3) moves/s: median 428876   [431122, 341488, 432445, 428876, 428222]
  ours python binding random (uniform over legal moves) games/s: median 10797.3   [10895.2, 6968.2, 10949.1, 10770.3, 10797.3]
per call
  copy: research python State.copy() us: median 16.4894   [16.3768, 27.7469, 16.7768, 16.4894, 16.1074]
  copy: research numba copy_state() called from python us: median 5.24074   [5.15864, 8.83646, 4.96692, 5.24074, 5.29297]
  copy: research numba copy_into loop inside numba us: median 5.90151   [5.90151, 10.3495, 5.88412, 5.94403, 5.89355]
  copy: ours python Game.copy() us: median 0.248091   [0.249152, 0.422357, 0.244398, 0.248091, 0.241321]
  legal moves: research python legal_moves() over random-game positions (74.8 moves/position) us: median 64.8947   [65.4063, 106.268, 64.3045, 64.8947, 63.7429]
  legal moves: ours python legal_moves() over random-game positions (72.1 moves/position) us: median 0.739557   [0.739557, 1.04042, 0.781604, 0.713558, 0.694363]
  legal moves: research numba gen_placements+piece_free over random-game positions (76.1 moves/position) us: median 3.86396   [3.82682, 5.486, 3.86396, 3.89382, 3.85779]
memory: research numba state arrays total 55846 bytes (42050, 144, 288, 1152, 576, 576, 576, 4608, 4608, 1152, 44, 72)
memory: research python State deep size at ply 35 (excluding shared tileset) 65666 bytes
memory: ours snapshot() 3722 bytes (sizeof(State) in C++)
[uptime]  01:05:30 up  2:23,  1 user,  load average: 3.64, 4.58, 10.68

===== 探索 1コア（CPU 4） =====
[uptime]  01:05:30 up  2:23,  1 user,  load average: 3.64, 4.58, 10.68
part=search args={'part': 'search', 'research': '../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 1, 'workers': 1, 'games': 8}
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 0.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 1.5s incl. position setup)
  (fmcts sims=12000 eval=champion depth=10 (README strongest): wall 1.9s incl. position setup)
rep 0 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 0.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 1.5s incl. position setup)
  (fmcts sims=12000 eval=champion depth=10 (README strongest): wall 2.1s incl. position setup)
rep 1 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 0.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 1.5s incl. position setup)
  (fmcts sims=12000 eval=champion depth=10 (README strongest): wall 2.3s incl. position setup)
rep 2 done
search throughput (median of reps)
  research fmcts sims=2000 eval=champion depth=0 (linear eval only) x1 proc: sims/s: median 70324.7   [70324.7, 70972.1, 69337.3]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop) x1 proc: sims/s: median 26629.7   [26768.8, 26629.7, 26297]
  research fmcts sims=12000 eval=champion depth=10 (README strongest) x1 proc: sims/s: median 23157.6   [26204.7, 23157.6, 19867]
  ours SearchSession sims=2000 fixed eval threads=1 slots=1: sims/s: median 102197   [124312, 102197, 89329.7]
  ours SearchSession sims=2000 fixed eval threads=1 slots=64: sims/s: median 141668   [141668, 142284, 106058]
per move
  research fmcts sims=2000 eval=champion depth=0 (linear eval only): s/move (per process): median 0.0284395   [0.0284395, 0.0281801, 0.0288445]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop): s/move (per process): median 0.0751042   [0.0747139, 0.0751042, 0.0760544]
  research fmcts sims=12000 eval=champion depth=10 (README strongest): s/move (per process): median 0.518189   [0.457933, 0.518189, 0.604016]
  ours sims=2000 slots=1 threads=1: s/move: median 0.0195701   [0.0160885, 0.0195701, 0.022389]
[uptime]  01:05:50 up  2:23,  1 user,  load average: 3.39, 4.46, 10.51

===== 探索 4コア（CPU 2-5、別々の物理コア） =====
[uptime]  01:05:50 up  2:23,  1 user,  load average: 3.39, 4.46, 10.51
part=search args={'part': 'search', 'research': '../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 4, 'workers': 4, 'games': 8}
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 0.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 2.0s incl. position setup)
rep 0 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 1.2s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 1.9s incl. position setup)
rep 1 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 1.2s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 1.6s incl. position setup)
rep 2 done
search throughput (median of reps)
  research fmcts sims=2000 eval=champion depth=0 (linear eval only) x4 proc: sims/s: median 256627   [274547, 212864, 256627]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop) x4 proc: sims/s: median 95233.7   [88931.5, 95233.7, 103198]
  ours SearchSession sims=2000 fixed eval threads=4 slots=1: sims/s: median 122738   [116302, 124289, 122738]
  ours SearchSession sims=2000 fixed eval threads=4 slots=64: sims/s: median 272802   [272802, 230545, 273705]
per move
  research fmcts sims=2000 eval=champion depth=0 (linear eval only): s/move (per process): median 0.0300363   [0.0290574, 0.0320021, 0.0300363]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop): s/move (per process): median 0.0803353   [0.0803353, 0.0814707, 0.0770358]
  ours sims=2000 slots=1 threads=4: s/move: median 0.0162949   [0.0171966, 0.0160915, 0.0162949]
[uptime]  01:06:02 up  2:24,  1 user,  load average: 3.78, 4.51, 10.46

===== 探索 全コア（24論理CPU、taskset なし） =====
[uptime]  01:06:02 up  2:24,  1 user,  load average: 3.78, 4.51, 10.46
part=search args={'part': 'search', 'research': '../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 0, 'workers': 24, 'games': 8}
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 2.0s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 3.0s incl. position setup)
rep 0 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 1.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 3.1s incl. position setup)
rep 1 done
  (fmcts sims=2000 eval=champion depth=0 (linear eval only): wall 1.9s incl. position setup)
  (fmcts sims=2000 eval=champion depth=10 (self-play loop): wall 3.1s incl. position setup)
rep 2 done
search throughput (median of reps)
  research fmcts sims=2000 eval=champion depth=0 (linear eval only) x24 proc: sims/s: median 837618   [793796, 837618, 839820]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop) x24 proc: sims/s: median 329980   [330176, 318770, 329980]
  ours SearchSession sims=2000 fixed eval threads=0 slots=1: sims/s: median 118939   [112826, 124482, 118939]
  ours SearchSession sims=2000 fixed eval threads=0 slots=64: sims/s: median 181079   [185558, 181079, 180546]
per move
  research fmcts sims=2000 eval=champion depth=0 (linear eval only): s/move (per process): median 0.0500127   [0.0476137, 0.0505415, 0.0500127]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop): s/move (per process): median 0.130198   [0.131195, 0.129575, 0.130198]
  ours sims=2000 slots=1 threads=0: s/move: median 0.0168154   [0.0177264, 0.0160666, 0.0168154]
[uptime]  01:06:23 up  2:24,  1 user,  load average: 10.66, 6.05, 10.84

===== C++: bench_search 256 slot × 2000探索（1・4・24スレッド） =====
[uptime]  01:06:23 up  2:24,  1 user,  load average: 10.66, 6.05, 10.84
threads=1: 99745 simulations/s, 99795 leaves/s, 1434.9 leaves/collect, memory 1618 KB/slot
threads=4: 248856 simulations/s, 248980 leaves/s, 1472.0 leaves/collect, memory 1643 KB/slot
threads=0: 357522 simulations/s, 357701 leaves/s, 1472.0 leaves/collect, memory 1643 KB/slot
threads=1: 119100 simulations/s, 119159 leaves/s, 1434.9 leaves/collect, memory 1618 KB/slot
threads=4: 234514 simulations/s, 234631 leaves/s, 1434.9 leaves/collect, memory 1618 KB/slot
threads=0: 358085 simulations/s, 358264 leaves/s, 1472.0 leaves/collect, memory 1643 KB/slot
threads=1: 112895 simulations/s, 112951 leaves/s, 1434.9 leaves/collect, memory 1618 KB/slot
threads=4: 266834 simulations/s, 266967 leaves/s, 1472.0 leaves/collect, memory 1643 KB/slot
threads=0: 355826 simulations/s, 356003 leaves/s, 1472.0 leaves/collect, memory 1643 KB/slot
[uptime]  01:06:56 up  2:24,  1 user,  load average: 9.07, 6.11, 10.68

===== 自己対戦の見積もり（4コア、CPU 2-5） =====
[uptime]  01:06:56 up  2:24,  1 user,  load average: 9.07, 6.11, 10.68
part=selfplay args={'part': 'selfplay', 'research': '../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 4, 'workers': 4, 'games': 8}
research self-play 8 games (2000 sims/move, depth=10, workers=4): 10.9 s, 568 positions -> 200 games ~ 4.5 min
ours self-play 200 games (2000 sims/move, fixed eval, no network, threads=4): 101.9 s, 14186 moves
research self-play 8 games (2000 sims/move, depth=10, workers=4): 11.2 s, 568 positions -> 200 games ~ 4.7 min
ours self-play 200 games (2000 sims/move, fixed eval, no network, threads=4): 98.8 s, 14186 moves
research self-play 8 games (2000 sims/move, depth=10, workers=4): 10.4 s, 568 positions -> 200 games ~ 4.3 min
ours self-play 200 games (2000 sims/move, fixed eval, no network, threads=4): 99.3 s, 14186 moves
[uptime]  01:12:29 up  2:30,  1 user,  load average: 7.58, 6.76, 9.58
2026-11-25T01:12:29+09:00


===== 探索 slots=256（こちらの束を大きく。4コア CPU 2-5 と 全コア） =====
[uptime]  01:12:48 up  2:30,  1 user,  load average: 6.41, 6.55, 9.46
search throughput (median of reps)
  research fmcts sims=2000 eval=champion depth=0 (linear eval only) x4 proc: sims/s: median 273716   [262474, 273716, 275964]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop) x4 proc: sims/s: median 102858   [102858, 103244, 101867]
  ours SearchSession sims=2000 fixed eval threads=4 slots=1: sims/s: median 123912   [116364, 124112, 123912]
  ours SearchSession sims=2000 fixed eval threads=4 slots=256: sims/s: median 256935   [276587, 252331, 256935]
per move
  research fmcts sims=2000 eval=champion depth=0 (linear eval only): s/move (per process): median 0.0289655   [0.0293629, 0.0289655, 0.0289556]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop): s/move (per process): median 0.076796   [0.0770339, 0.0765948, 0.076796]
  ours sims=2000 slots=1 threads=4: s/move: median 0.0161405   [0.0171874, 0.0161144, 0.0161405]
[uptime]  01:13:08 up  2:31,  1 user,  load average: 6.43, 6.54, 9.40
search throughput (median of reps)
  research fmcts sims=2000 eval=champion depth=0 (linear eval only) x24 proc: sims/s: median 815466   [787733, 815466, 873162]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop) x24 proc: sims/s: median 329619   [336066, 329619, 318743]
  ours SearchSession sims=2000 fixed eval threads=0 slots=1: sims/s: median 120317   [107229, 120317, 120548]
  ours SearchSession sims=2000 fixed eval threads=0 slots=256: sims/s: median 429688   [433564, 429412, 429688]
per move
  research fmcts sims=2000 eval=champion depth=0 (linear eval only): s/move (per process): median 0.0494194   [0.050885, 0.0494194, 0.0492307]
  research fmcts sims=2000 eval=champion depth=10 (self-play loop): s/move (per process): median 0.130332   [0.130332, 0.131311, 0.129489]
  ours sims=2000 slots=1 threads=0: s/move: median 0.0166227   [0.0186517, 0.0166227, 0.0165909]
[uptime]  01:13:31 up  2:31,  1 user,  load average: 10.93, 7.62, 9.68

===== bench_playout（HEAD）全出力 3回, CPU 4 =====
[uptime]  01:16:06 up  2:34,  1 user,  load average: 7.67, 7.59, 9.34
sizeof(State) = 3722 bytes
random playout: 2322190 moves/s, 32716 games/s (71.0 moves/game, checksum 23329)
copy State: 35.8 ns
gen_moves (mid-game, 22 moves): 56.4 ns
sizeof(State) = 3722 bytes
random playout: 2410917 moves/s, 33966 games/s (71.0 moves/game, checksum 24555)
copy State: 35.6 ns
gen_moves (mid-game, 20 moves): 67.2 ns
sizeof(State) = 3722 bytes
random playout: 2426071 moves/s, 34179 games/s (71.0 moves/game, checksum 24240)
copy State: 38.1 ns
gen_moves (mid-game, 48 moves): 91.1 ns
[uptime]  01:16:18 up  2:34,  1 user,  load average: 7.91, 7.65, 9.34

===== bench_playout M1(978ebbc) vs HEAD, 交互に15回, CPU 4 =====
[uptime]  01:13:39 up  2:31,  1 user,  load average: 9.64, 7.45, 9.60
1 M1 2502790
1 HEAD 2272379
2 M1 2605576
2 HEAD 2490969
3 M1 2605860
3 HEAD 2500841
4 M1 2631244
4 HEAD 2165682
5 M1 2030471
5 HEAD 2107925
6 M1 2576675
6 HEAD 2399347
7 M1 1305832
7 HEAD 2258965
8 M1 2550133
8 HEAD 2443606
9 M1 2536471
9 HEAD 1990527
10 M1 2093519
10 HEAD 1986805
11 M1 2289953
11 HEAD 2006535
12 M1 2064994
12 HEAD 1993619
13 M1 2098396
13 HEAD 2474096
14 M1 2203622
14 HEAD 1330599
15 M1 2188549
15 HEAD 2062810
[uptime]  01:15:37 up  2:33,  1 user,  load average: 9.08, 7.78, 9.46
```

# 終盤の読み切り（M4）

`docs/SOLVER.md`「採用の前に測ること」の 1 と、網なしで測れる範囲の直接対局。計測のコードは `bench/solver_endgame.py`
（`dist`・`diff`・`match`）、軽い版は `pytest -m performance` の `test_solver_speed`。

この節の値はすべて規則の版 1（同点は引き分け。必勝・必敗に入らず、勝つ確率と得点率では 0.5 と数えた）での計測で、
測り直していない。いまの `bench/solver_endgame.py` は同点を後手の勝ちとして数える（`docs/RULES.md`「勝敗」）。

## 測定条件

| 項目 | 値 |
|---|---|
| 日付 | 2026-11-25 02:00〜02:40（JST） |
| CPU | AMD Ryzen 9 7900X（24論理CPU）。Python binding は portable の `-O3`（`pip install -e .`） |
| こちら | ccarcassonne `03dbe96` |
| 局面 | 公式の貪欲法（meeple_cost 2.5、epsilon 0.05）どうしの対局から、山札の残りが r 枚になった AWAIT_MOVE の局面（1局に r ごと1つ） |
| 1スレッド | `solve_batch`（局面ごとに1スレッド、8局面を並列）。全スレッドは `solve(threads=0)` を1局面ずつ |
| 上限 | r ≤ 4 は 1局面 10 秒、r = 5 は 5 秒（届いたら未完了として数える。分位点は上限の値で数える） |
| 負荷平均 | 2.4〜3.6（r ≤ 3 の大半）、7〜17（r = 3 の期待得点差・r = 4）、11〜26（r = 5）、10〜21（対局）。学習側の走行（GPU と CPU 数コア）が並行していた。r ≥ 4 の全スレッドの値は負荷の影響を受けている |

方式: **証明**（`exact=False`。必勝・必敗だけ）、**勝つ確率**（`score_diff=False`。証明 → 勝つ確率の厳密値）、
**期待得点差まで**（既定。さらに辞書式の2回目）。

## r ごとの分布（中央値 / 90%点 / 最悪）

| r | 局面 | 合法手 | 内訳（必勝・必敗・その他） |
|---|---|---|---|
| 0 | 300 | 42 / 161 / 351 | 149・147・4（引き分け） |
| 1 | 300 | 44 / 171 / 394 | 148・148・4 |
| 2 | 300 | 43 / 157 / 353 | 150・138・12 |
| 3 | 300 | 44 / 171 / 425 | 137・133・30 |
| 4 | 200 | 42 / 160 / 343 | 86・84・27（全スレッドの勝つ確率で。未完了 3） |
| 5 | 60 | 39 / 185 / 328 | 8・19・1（全スレッドの勝つ確率で。未完了 32） |

時間（ms）。括弧は上限までに終わらなかった局面の数。

| r | 方式 | 1スレッド | 全スレッド | 1秒以内（全スレッド） |
|---|---|---|---|---|
| 0 | 証明 | 0.04 / 0.12 / 0.35 | 0.75 / 1.2 / 3.5 | 100% |
| 0 | 期待得点差まで | 0.05 / 0.16 / 0.46 | 1.3 / 1.7 / 3.7 | 100% |
| 1 | 証明 | 0.07 / 0.18 / 2.9 | 0.73 / 1.1 / 2.1 | 100% |
| 1 | 期待得点差まで | 0.16 / 0.51 / 4.9 | 1.2 / 1.6 / 3.9 | 100% |
| 2 | 証明 | 0.76 / 11 / 59 | 0.91 / 2.0 / 6.4 | 100% |
| 2 | 勝つ確率 | 0.81 / 13 / 65 | 0.89 / 2.3 / 10 | 100% |
| 2 | 期待得点差まで | 7.3 / 49 / 309 | 1.9 / 6.7 / 28 | 100% |
| 3 | 証明 | 10 / 51 / 652 | 6.5 / 40 / 202 | 100% |
| 3 | 勝つ確率 | 12 / 79 / 2,467 | 7.4 / 54 / 308 | 100% |
| 3 | 期待得点差まで | 514 / 4,975 / ≥10,000（13） | 73 / 542 / 3,290 | 95% |
| 4 | 証明 | 245 / 2,508 / ≥10,000（8） | 82 / 575 / 4,898 | 94% |
| 4 | 勝つ確率 | 339 / ≥10,000 / ≥10,000（25） | 94 / 1,564 / ≥10,000（3） | 86% |
| 5 | 証明 | 3,602 / ≥5,000 / ≥5,000（24） | 1,905 / ≥5,000 / ≥5,000（20） | 35% |
| 5 | 勝つ確率 | ≥5,000 / ≥5,000 / ≥5,000（37） | ≥5,000 / ≥5,000 / ≥5,000（32） | 25% |

節点数（1スレッド、中央値 / 90%点 / 最悪）: r = 2 の証明 1,296 / 1.2万 / 13.8万、r = 3 の証明 1.9万 / 8.6万 / 133万、
勝つ確率 2.2万 / 17万 / 525万、期待得点差まで 134万 / 1,093万 / 2,962万、r = 4 の証明 41万 / 380万 / 2,068万。1スレッドで
約 150〜300万節点/秒。

- r = 0・1 の勝つ確率は証明と同じ（証明で決着しない局面もすぐ解ける）ので表から省いた。r ≤ 2 は全スレッドよりも
  1スレッドが速い（スレッドを作る約 1 ms が効く）。
- ほとんどの局面は証明で決着する（r = 3 で 90%、r = 4 で 85%）。勝つ確率の厳密値の手間は、証明で決着しない局面に集まる。
- 期待得点差まで（辞書式の2回目）は勝つ確率の数十倍重い（勝つ確率が決まった後の得点差の比較では、引きの節点の
  打ち切りがほとんど効かない）。r = 4 では測っていない（r = 3 の全スレッドで 90%点 0.54 秒）。

## 読み切りの手と貪欲法の手の食い違い

`diff`（r ごとに300局面、全スレッドの勝つ確率）。「劣る手」は、その手の勝つ確率の厳密値（`moves=[手]`）が読み切りの最善より
小さい局面の割合。差は勝つ確率（引き分け 0.5）の差。1手読みは「今終局したときの得点差」が最大の手（meeple_cost 0）。

| r | 公式の貪欲法: 劣る手 | 差の平均（劣る局面だけ） | 1手読み: 劣る手 | 差の平均（劣る局面だけ） |
|---|---|---|---|---|
| 1 | 1.3% | 0.010（0.75） | 0.3% | 0.003（1.00） |
| 2 | 5.7% | 0.026（0.46） | 7.0% | 0.033（0.46） |
| 3 | 9.7% | 0.025（0.26） | 10.7% | 0.026（0.24） |

r = 0 は測っていない（最後の1手の読み切りは1手読みと同じ「得点差が最大の手」。貪欲法はミープルの費用の分だけ違いうる）。
読み切りに切り替える側の見積もり: 1局で読み切りが指すのは r が R 以下の手番の約半分なので、R = 3 なら
（0.025 + 0.026 + 0.010）÷ 2 ≈ 0.03 の得点率の上積み（相手が貪欲法のまま、という条件つき）。

## 直接対局（公式の貪欲法 対 「r ≤ R で読み切りに切り替える公式の貪欲法」）

`match`。1,000 seed × 先後入れ替えの 2,000局。引きの乱数と手の乱数を分け、両者とも r > R までは同じ手を指すので、
先後の2局は終盤まで同じ局になる（差は読み切りの手だけ）。読み切りは期待得点差まで（局面ごとに1スレッド、上限 3 秒。
TIMEOUT なら貪欲法の手。期待得点差が未完了でも勝つ確率が解けていればその手）。標準誤差は seed の組ごとの平均から。

| R | 読み切り側の得点率 | 読み切りで指した手（貪欲法と違う手） | TIMEOUT | 先後で結果の違う組 | 時間 |
|---|---|---|---|---|---|
| 1 | 0.5068 ± 0.0017 | 2,000（1,281） | 0 | 274 / 1,000 | 3 秒 |
| 2 | 0.5170 ± 0.0027 | 3,000（1,880） | 0 | 462 / 1,000 | 5 秒 |
| 3 | 0.5265 ± 0.0034 | 3,998（2,502） | 2 | 625 / 1,000 | 125 秒 |
| 4 | 0.5292 ± 0.0036 | 4,838（3,019） | 162 | 664 / 1,000 | 489 秒 |

- 「貪欲法と違う手」は、勝ち負けに関係のない同値の選び分け（期待得点差・手の番号）でも数える。
- R = 3 の上積み（+0.027）は上の見積もり（約 0.03）と合う。R = 4 は R = 3 との差（+0.003）が標準誤差の範囲で、
  時間は約4倍（r = 4 の 1スレッドで 3 秒の上限に 162 手が届いた）。網のない貪欲法どうしでの値なので、網と探索のある
  対局での効果は学習側の網ができてから測る（`docs/SOLVER.md`「採用の前に測ること」の 2）。

## 生の出力（終盤の読み切り）

```
===== bench/solver_endgame.py（dist_r0-3.txt） =====
# dist games=300 seed=1 cap_ms=10000 cpus=24 load average 2.35 2.81 3.59

## r=0 局面 300  合法手 中央値 42 / 90% 161.1 / 最悪 351
proof threads=  1  節点 中央値 17 / 90% 150.6 / 最悪 702  ms 中央値 0.04017 / 90% 0.1183 / 最悪 0.3452  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'UNPROVEN': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
proof threads=all  節点 中央値 17 / 90% 150.6 / 最悪 702  ms 中央値 0.7476 / 90% 1.179 / 最悪 3.516  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'UNPROVEN': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=  1  節点 中央値 17 / 90% 156.2 / 最悪 702  ms 中央値 0.04081 / 90% 0.1088 / 最悪 0.4298  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=all  節点 中央値 17 / 90% 156.2 / 最悪 702  ms 中央値 0.773 / 90% 1.188 / 最悪 2.288  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
full  threads=  1  節点 中央値 87 / 90% 265.1 / 最悪 1053  ms 中央値 0.05129 / 90% 0.1627 / 最悪 0.455  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
full  threads=all  節点 中央値 87 / 90% 265.1 / 最悪 1053  ms 中央値 1.25 / 90% 1.741 / 最悪 3.707  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 149, 'LOSS': 147, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)

## r=1 局面 300  合法手 中央値 43.5 / 90% 171.1 / 最悪 394
proof threads=  1  節点 中央値 120 / 90% 534.6 / 最悪 9230  ms 中央値 0.06815 / 90% 0.1779 / 最悪 2.931  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'UNPROVEN': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
proof threads=all  節点 中央値 192 / 90% 714.9 / 最悪 9230  ms 中央値 0.7305 / 90% 1.136 / 最悪 2.091  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'UNPROVEN': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=  1  節点 中央値 120 / 90% 534.6 / 最悪 9230  ms 中央値 0.06771 / 90% 0.1736 / 最悪 3.142  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=all  節点 中央値 191 / 90% 789.1 / 最悪 9230  ms 中央値 0.6749 / 90% 1.125 / 最悪 2.426  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
full  threads=  1  節点 中央値 483.5 / 90% 1643 / 最悪 1.389e+04  ms 中央値 0.1557 / 90% 0.5063 / 最悪 4.865  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
full  threads=all  節点 中央値 695.5 / 90% 2646 / 最悪 1.42e+04  ms 中央値 1.235 / 90% 1.647 / 最悪 3.908  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'LOSS': 148, 'WIN': 148, 'SOLVED': 4} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)

## r=2 局面 300  合法手 中央値 43 / 90% 157.1 / 最悪 353
proof threads=  1  節点 中央値 1296 / 90% 1.166e+04 / 最悪 1.377e+05  ms 中央値 0.764 / 90% 11.45 / 最悪 59.25  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'UNPROVEN': 12} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
proof threads=all  節点 中央値 3046 / 90% 2.31e+04 / 最悪 1.377e+05  ms 中央値 0.9126 / 90% 2.006 / 最悪 6.443  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'UNPROVEN': 12} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=  1  節点 中央値 1316 / 90% 1.184e+04 / 最悪 1.377e+05  ms 中央値 0.808 / 90% 13.34 / 最悪 64.61  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'SOLVED': 12} 未完了 0  (wall 0s, load average 2.35 2.81 3.59)
win   threads=all  節点 中央値 3074 / 90% 2.393e+04 / 最悪 1.377e+05  ms 中央値 0.8892 / 90% 2.331 / 最悪 10.05  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'SOLVED': 12} 未完了 0  (wall 0s, load average 2.72 2.88 3.61)
full  threads=  1  節点 中央値 1.59e+04 / 90% 1.179e+05 / 最悪 7.945e+05  ms 中央値 7.332 / 90% 49.29 / 最悪 308.7  ≤0.1s 97% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'SOLVED': 12} 未完了 0  (wall 1s, load average 2.72 2.88 3.61)
full  threads=all  節点 中央値 2.344e+04 / 90% 1.435e+05 / 最悪 8.928e+05  ms 中央値 1.939 / 90% 6.695 / 最悪 28.36  ≤0.1s 100% ≤1s 100% ≤3s 100%  {'WIN': 150, 'LOSS': 138, 'SOLVED': 12} 未完了 0  (wall 1s, load average 2.72 2.88 3.61)

## r=3 局面 300  合法手 中央値 44 / 90% 170.5 / 最悪 425
proof threads=  1  節点 中央値 1.862e+04 / 90% 8.59e+04 / 最悪 1.327e+06  ms 中央値 10.48 / 90% 50.85 / 最悪 651.5  ≤0.1s 96% ≤1s 100% ≤3s 100%  {'LOSS': 133, 'WIN': 137, 'UNPROVEN': 30} 未完了 0  (wall 1s, load average 2.72 2.88 3.61)
proof threads=all  節点 中央値 9.666e+04 / 90% 3.955e+05 / 最悪 4.282e+06  ms 中央値 6.511 / 90% 40.01 / 最悪 201.8  ≤0.1s 96% ≤1s 100% ≤3s 100%  {'LOSS': 133, 'WIN': 137, 'UNPROVEN': 30} 未完了 0  (wall 5s, load average 3.31 3.00 3.64)
win   threads=  1  節点 中央値 2.236e+04 / 90% 1.688e+05 / 最悪 5.248e+06  ms 中央値 11.98 / 90% 79.42 / 最悪 2467  ≤0.1s 93% ≤1s 99% ≤3s 100%  {'LOSS': 133, 'WIN': 137, 'SOLVED': 30} 未完了 0  (wall 3s, load average 3.20 2.98 3.63)
win   threads=all  節点 中央値 1.09e+05 / 90% 6.826e+05 / 最悪 7.763e+06  ms 中央値 7.394 / 90% 53.74 / 最悪 308.1  ≤0.1s 95% ≤1s 100% ≤3s 100%  {'LOSS': 133, 'WIN': 137, 'SOLVED': 30} 未完了 0  (wall 6s, load average 3.59 3.06 3.65)
full  threads=  1  節点 中央値 1.343e+06 / 90% 1.093e+07 / 最悪 2.962e+07  ms 中央値 513.6 / 90% 4975 / 最悪 1e+04  ≤0.1s 9% ≤1s 68% ≤3s 86%  {'LOSS': 133, 'WIN': 137, 'SOLVED': 30} 未完了 13  (wall 64s, load average 6.91 4.25 4.03)
full  threads=all  節点 中央値 1.686e+06 / 90% 1.56e+07 / 最悪 1.057e+08  ms 中央値 73.44 / 90% 542 / 最悪 3290  ≤0.1s 60% ≤1s 95% ≤3s 100%  {'LOSS': 133, 'WIN': 137, 'SOLVED': 30} 未完了 0  (wall 62s, load average 17.22 7.78 5.27)

===== bench/solver_endgame.py（dist_r4.txt） =====
# dist games=300 seed=1 cap_ms=10000 cpus=24 load average 12.61 7.34 5.17

## r=4 局面 200  合法手 中央値 42 / 90% 159.8 / 最悪 343
proof threads=  1  節点 中央値 4.138e+05 / 90% 3.796e+06 / 最悪 2.068e+07  ms 中央値 245.3 / 90% 2508 / 最悪 1e+04  ≤0.1s 37% ≤1s 76% ≤3s 91%  {'WIN': 86, 'LOSS': 76, 'UNPROVEN': 30, 'TIMEOUT': 8} 未完了 8  (wall 30s, load average 10.71 7.40 5.26)
proof threads=all  節点 中央値 1.673e+06 / 90% 9.634e+06 / 最悪 4.377e+07  ms 中央値 81.97 / 90% 574.8 / 最悪 4898  ≤0.1s 56% ≤1s 94% ≤3s 100%  {'WIN': 86, 'LOSS': 84, 'UNPROVEN': 30} 未完了 0  (wall 46s, load average 14.03 8.61 5.77)
win   threads=  1  節点 中央値 5.757e+05 / 90% 1.484e+07 / 最悪 2.525e+07  ms 中央値 339.2 / 90% 1e+04 / 最悪 1e+04  ≤0.1s 34% ≤1s 66% ≤3s 80%  {'WIN': 86, 'LOSS': 76, 'SOLVED': 13, 'TIMEOUT': 25} 未完了 25  (wall 53s, load average 11.15 8.67 5.94)
win   threads=all  節点 中央値 1.869e+06 / 90% 2.813e+07 / 最悪 3.118e+08  ms 中央値 94.14 / 90% 1564 / 最悪 1e+04  ≤0.1s 52% ≤1s 86% ≤3s 94%  {'WIN': 86, 'LOSS': 84, 'SOLVED': 27, 'TIMEOUT': 3} 未完了 3  (wall 135s, load average 16.95 12.40 7.74)

===== bench/solver_endgame.py（dist_r5.txt） =====
# dist games=100 seed=1 cap_ms=5000 cpus=24 load average 12.42 11.66 7.60

## r=5 局面 60  合法手 中央値 39 / 90% 185.2 / 最悪 328
proof threads=  1  節点 中央値 4.992e+06 / 90% 1.104e+07 / 最悪 1.37e+07  ms 中央値 3602 / 90% 5000 / 最悪 5002  ≤0.1s 0% ≤1s 18% ≤3s 45%  {'LOSS': 8, 'WIN': 15, 'UNPROVEN': 13, 'TIMEOUT': 24} 未完了 24  (wall 26s, load average 10.85 11.36 7.61)
proof threads=all  節点 中央値 3.06e+07 / 90% 1.145e+08 / 最悪 1.311e+08  ms 中央値 1905 / 90% 5002 / 最悪 5003  ≤0.1s 3% ≤1s 35% ≤3s 62%  {'LOSS': 19, 'WIN': 8, 'UNPROVEN': 13, 'TIMEOUT': 20} 未完了 20  (wall 152s, load average 23.36 16.13 9.94)
win   threads=  1  節点 中央値 7.121e+06 / 90% 1.168e+07 / 最悪 1.422e+07  ms 中央値 5000 / 90% 5001 / 最悪 5001  ≤0.1s 0% ≤1s 5% ≤3s 23%  {'LOSS': 8, 'WIN': 15, 'TIMEOUT': 37} 未完了 37  (wall 33s, load average 16.51 15.23 9.87)
win   threads=all  節点 中央値 5.869e+07 / 90% 1.246e+08 / 最悪 1.583e+08  ms 中央値 5001 / 90% 5002 / 最悪 5003  ≤0.1s 2% ≤1s 25% ≤3s 45%  {'LOSS': 19, 'WIN': 8, 'TIMEOUT': 32, 'SOLVED': 1} 未完了 32  (wall 195s, load average 25.64 20.70 13.09)

===== bench/solver_endgame.py（diff.txt） =====
# diff games=300 seed=2 cap_ms=10000 load average 20.18 19.74 12.90
r=1 局面 300（解けた 300）  公式の貪欲法: 勝つ確率が劣る手 1.3%、差の平均 0.0100（劣る局面だけの平均 0.7500）  1手読み: 勝つ確率が劣る手 0.3%、差の平均 0.0033（劣る局面だけの平均 1.0000）
r=2 局面 300（解けた 300）  公式の貪欲法: 勝つ確率が劣る手 5.7%、差の平均 0.0258（劣る局面だけの平均 0.4559）  1手読み: 勝つ確率が劣る手 7.0%、差の平均 0.0325（劣る局面だけの平均 0.4643）
r=3 局面 300（解けた 300）  公式の貪欲法: 勝つ確率が劣る手 9.7%、差の平均 0.0253（劣る局面だけの平均 0.2615）  1手読み: 勝つ確率が劣る手 10.7%、差の平均 0.0258（劣る局面だけの平均 0.2422）

===== bench/solver_endgame.py（match.txt） =====
# match R=1 pairs=1000 max_ms=3000 batch_threads=8 load average 18.06 19.34 12.91
R=1: 読み切り側の得点率 0.5068 ± 0.0017（seed の組ごとの標準誤差、2000局）  読み切りで指した手 2000（その局面で貪欲法が選んだ手と違う 1281）、TIMEOUT 0、先後で結果の違う組 274/1000  wall 3s  load average 18.06 19.34 12.91
# match R=2 pairs=1000 max_ms=3000 batch_threads=8 load average 18.06 19.34 12.91
R=2: 読み切り側の得点率 0.5170 ± 0.0027（seed の組ごとの標準誤差、2000局）  読み切りで指した手 3000（その局面で貪欲法が選んだ手と違う 1880）、TIMEOUT 0、先後で結果の違う組 462/1000  wall 5s  load average 16.77 19.05 12.86
# match R=3 pairs=1000 max_ms=3000 batch_threads=8 load average 16.77 19.05 12.86
R=3: 読み切り側の得点率 0.5265 ± 0.0034（seed の組ごとの標準誤差、2000局）  読み切りで指した手 3998（その局面で貪欲法が選んだ手と違う 2502）、TIMEOUT 2、先後で結果の違う組 625/1000  wall 125s  load average 10.59 15.83 12.45
# match R=4 pairs=1000 max_ms=3000 batch_threads=8 load average 8.73 15.17 12.28
R=4: 読み切り側の得点率 0.5292 ± 0.0036（seed の組ごとの標準誤差、2000局）  読み切りで指した手 4838（その局面で貪欲法が選んだ手と違う 3019）、TIMEOUT 162、先後で結果の違う組 664/1000  wall 489s  load average 9.85 10.90 11.23
```
