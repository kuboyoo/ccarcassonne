# AGENTS.md

日本語で簡潔かつ丁寧に回答してください。

## このリポジトリの責務

- カルカソンヌ（基本72枚・2人対戦）のルールエンジン、合法手生成、局面更新、観測の符号化、木探索、C++/Python binding。
- 学習・網・実験・モデル・棋譜データは `dlcarcassonne` の責務で、ここには置かない。

## 開発の進め方（必ずこの順）

1. 資料を更新する（`docs/`）。資料ファースト。矛盾や古い記述を残さない。
2. テストを書く（TDD）。
3. 最小実装する。
4. 不要コードと資料の矛盾がないか最終確認する。

開発中の社内向けプロジェクトなので、後方互換・データ移行は行わない。常に理想的で KISS なコードに書き換え、古い経路は消す。

## 資料

- `docs/RULES.md`: ルールの正本。
- `docs/DESIGN.md`: エンジンの設計の正本（データ構造・API・検証・性能目標）。
- `docs/ROADMAP.md`: 段階と進捗。作業の前後に更新する。
- `docs/PROTOCOL.md`: UCP（手・局面 CPN・棋譜 KIFU の表記と通信）の正本。実装は `python/ccarcassonne/ucp.py`。
- `docs/WASM.md`: ブラウザ用の WebAssembly のビルド（C の境界・JS の包み・先方の JS エンジンとの対応）の正本。実装は `wasm/`。

## 確認コマンド

```bash
.venv/bin/pip install -e .          # 拡張をビルド
.venv/bin/python -m pytest -q       # 通常のテスト
.venv/bin/python -m pytest -q -m performance   # 性能の計測（通常のテストから分離）
cmake -S . -B build -DCCARCASSONNE_NATIVE=ON && cmake --build build -j && ctest --test-dir build   # C++ 自己検査
build/bench_playout                                                    # ベンチ（native）
build/bench_search                                                     # 探索のベンチ（native、決まった評価器）
build/bench_compare                                                    # carcassonne-research との比較用（docs/BENCHMARK.md）
NUMBA_CACHE_DIR=<作業用> python bench/compare_research.py engine|search|selfplay   # 先方との比較（numba の入った環境で。docs/BENCHMARK.md）
.venv/bin/python bench/solver_endgame.py dist|diff|match                            # 終盤の読み切りの計測と直接対局（docs/SOLVER.md・docs/BENCHMARK.md）
node bench/wasm_solve.mjs <局面.txt> --json <結果.json>                                # WASM（1スレッド）の読み切りの時間（局面は snapshot の hex。docs/WASM.md）
.venv/bin/python bench/solver_endgame.py positions|wasm-check                       # その局面の作成と native との照合（docs/WASM.md）
cmake -S . -B build/asan -DCCARCASSONNE_SANITIZE=ON && cmake --build build/asan -j && build/asan/selfcheck   # ASan/UBSan
cmake -S . -B build/tsan -DCCARCASSONNE_TSAN=ON && cmake --build build/tsan -j && build/tsan/selfcheck 1000   # TSan
source ~/emsdk/emsdk_env.sh && emcmake cmake -S . -B build/wasm && cmake --build build/wasm -j   # WASM（docs/WASM.md。tests/test_wasm.py が使う）
node bench/bench_wasm.mjs build/wasm                                   # WASM のベンチ
.venv/bin/python tools/gen_tiles.py                 # タイル表を作り直す
.venv/bin/python tools/gen_reference_traces.py      # 基準の棋譜を作り直す（../carcassonne-research が要る）
.venv/bin/python tools/gen_ucp_reference.py         # UCP の表記の基準データ tests/data/ucp/ を作り直す
```

`.venv` は `python3 -m venv .venv && .venv/bin/pip install numpy pytest pybind11 scikit-build-core` で作る。

## 禁止

- `.venv/`、`build/`、`*.so`、`__pycache__/` をコミットしない。
- 走行中のプロセスが読み込んでいる `.so` を `cp` や `pip install -e` で上書きしない（差し替えは `mv`）。
- `include/ccarcassonne/tiles_generated.h` を手で編集しない（`tools/gen_tiles.py` で作り直す）。
- `tests/data/ucp/` を手で編集しない（`tools/gen_ucp_reference.py` で作り直す）。
