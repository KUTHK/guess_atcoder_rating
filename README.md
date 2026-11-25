# AtCoder プログラマ能力推定 — 実験パイプライン

AtCoderの提出コードを使い、Ratingの回帰・色分類・クラスタリング等を比較する研究用リポジトリです。

この版は**フォルダの整理を中心とした移行版**です。既存の `src/`、`configs/`、`artifacts/` の相対配置を維持し、従来の `python -m src.*` 呼び出しを保持しました。研究アルゴリズムや既存の manifest / split の内容は変更していません。

## 主要ディレクトリ

```text
./
├── src/              # 現行の実験・モデル・共通処理 (従来のまま)
├── configs/          # YAML等の実験条件 (従来のまま)
├── artifacts/        # manifest、分割、選択データ (既存内容を保持)
├── outputs/          # 実験実行時の出力 (このZIPには未同梱)
├── scripts/          # Windows用バッチ（従来のルート直下から移動）
├── tools/
│   ├── plots/        # 独立したグラフ作成スクリプト
│   └── ast/          # 単独のAST確認ツール
├── figures/          # 保存済みグラフ・描画先
├── docs/             # 実験ごとの README と履歴
├── tests/            # テスト
├── legacy/           # 旧版 skill_pipeline（内容相違があるため保管）
├── requirements.txt
├── requirements-ast.txt
└── requirements-codebert.txt
```

## セットアップ（PowerShell／プロジェクトルート）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# ASTとTransformerの実験で必要なら
python -m pip install -r requirements-ast.txt -r requirements-codebert.txt
python -m pytest -q
```

`configs/*.yaml` の `data_dir` などは、実際の提出コードの位置に合わせてください。

## 実行コマンド

従来のバッチは `scripts/` の下へ移動しました。Windowsからプロジェクトルートで実行します。バッチ側で自動的にルートへ移動します。

```powershell
.\scripts\preview_language_size.bat
.\scripts\run_language_size.bat --languages cpp --skip-profile
.\scripts\prepare_short512.bat
.\scripts\run_short512.bat
.\scripts\run_plot_cpp_regression_raw_vs_ast.bat
```

直接モジュールを起動する場合、**従来どおり**ルートから実行できます。

```powershell
python -m src.run --help
python -m src.language_size_study --help
python -m src.short512_study --help
python -m tools.plots.plot_cpp_regression_raw_vs_ast --help
```

## 既存の学習結果について

- この配布用ZIPには `.venv/`・`outputs/`・学習済みの `.pt` が含まれていません。**元の作業フォルダを削除しないでください。**
- `artifacts/` には既存の manifest、split、選択情報を保持しています。これらは実験の再現性に関わるため、勝手に削除・再生成しないでください。
- 過去の図表への参照やバッチ名は、一部の過去のREADMEに古いまま残っています。最新コマンドはこのREADMEと `docs/INDEX.md` を参照してください。
- `.venv/` は以前の場所からコピーせず、新しい作業フォルダで再作成するのが確実です。

## 移行時に確認すること

1. 元フォルダはバックアップとして保持し、このZIPを**別フォルダ**に展開する。
2. 依存パッケージと `configs/*.yaml` のデータパスを確認する。
3. `python -m pytest -q` を実行する。
4. 必要な `outputs/` と `.pt` は元フォルダから別途コピーする。出力先パスを持つ既存のスクリプトは確認してから実行する。
5. 最初は `--check-only` または `--dry-run` のある処理で動作を確認する。

## 研究ドキュメント

- [ドキュメント索引](docs/INDEX.md)
- [旧実装の取り扱い](legacy/README.md)
- [整理時の変更一覧](docs/REORGANIZATION.md)

> 注意: Python側の大規模なモジュール分割は意図的に実施していません。現行の実験コマンドを壊さないことを優先した初期整理です。
