# carcassonne-research との速さの比較

`docs/ROADMAP.md`「効果測定」の 1（エンジン単体）と 2（探索）を測った記録。3（学習の1サイクル）は学習側（dlcarcassonne）の
準備がまだなので未測定。計測のコードは `bench/bench_compare.cpp`（C++）と `bench/compare_research.py`（Python。先方の
リポジトリを読むだけ）。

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

## 5. 未測定

| 項目 | 状態 |
|---|---|
| 3. 学習の1サイクル（自己対戦200局・2,000探索/手 → 学習 → 判定、こちらの構成） | 未測定（学習側の準備待ち） |
| こちらの既定の設定での 局/時・学習局面/時 | 未測定（同上） |
| 先方の1試行の学習・判定の時間 | 未測定（自己対戦部分だけ見積もった） |
| 静かな機械（負荷平均 4 未満）での全項目 | 未測定（学習側が並行して動いていた） |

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
part=engine args={'part': 'engine', 'research': '/home/kuboyu/workspace/repos/ccarcassonne/bench/../../carcassonne-research', 'reps': 5, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 1, 'workers': 1, 'games': 8}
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
part=search args={'part': 'search', 'research': '/home/kuboyu/workspace/repos/ccarcassonne/bench/../../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 1, 'workers': 1, 'games': 8}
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
part=search args={'part': 'search', 'research': '/home/kuboyu/workspace/repos/ccarcassonne/bench/../../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 4, 'workers': 4, 'games': 8}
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
part=search args={'part': 'search', 'research': '/home/kuboyu/workspace/repos/ccarcassonne/bench/../../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 0, 'workers': 24, 'games': 8}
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
part=selfplay args={'part': 'selfplay', 'research': '/home/kuboyu/workspace/repos/ccarcassonne/bench/../../carcassonne-research', 'reps': 3, 'seconds': 2.0, 'positions': 12, 'sims': 2000, 'slots': 64, 'threads': 4, 'workers': 4, 'games': 8}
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
