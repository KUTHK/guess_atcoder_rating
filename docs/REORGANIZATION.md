# フォルダ整理・変更記録

## 実施内容

1. `src/`, `configs/`, `artifacts/`, 依存関係ファイルを保持。
2. 元の `README.md` は `docs/archive/README_original.md` へ保存。各 `README_*.md` は `docs/experiments/` へ移動。
3. 39個の `.bat` を `scripts/` へ移動。`%~dp0` から1階層上をプロジェクトルートと認識するようパスを修正。
4. プロットスクリプトを `tools/plots/` へ移動し、生成画像のデフォルト保存先を `figures/` 配下に更新。
5. AST単体ツールを `tools/ast/` に移動。`ast_to_text (1).py` は**別実装**なので、`ast_to_text_alternative.py` として保存。
6. ルート直下の2つのテストを `tests/` に移動。移動したプロットツールへのテストimportを更新。
7. 元の `skill_pipeline/` を `legacy/skill_pipeline/` に移動。現行と異なる内容も維持。
8. 既存の `plots_*` / `example_graphs` を `figures/` にまとめ、Pythonバイトコードと `__pycache__` はZIPから省略。
9. 元のtree出力は `docs/archive/tree_original.txt` に保存。

## 意図的に実施していない変更

- `src/` 内の実験コード改変、モデル改変、関数名・引数名変更
- manifest/split の書換・削除
- 既存のモデルcheckpointの再生成
- `src` の大規模なPythonパッケージ統合
- 過去の個別READMEに記載された全コマンドの一括更新（歴史的資料として保持）

## Windows環境での注意

- `scripts/*.bat` はコード上のパスを移動先に対応させていますが、Windowsでの実行確認は未実施です。
- `src` 内の一部バッチ・学習スクリプトは `outputs` にある特定の実験日時の参照を前提とします。欠けている場合は元の実験結果をコピーするか、コマンド引数を確認してください。
- 過去のREADMEの `./run_XXX.bat` と書かれた場所は、通常 `./scripts/run_XXX.bat` へ読み替えます。
- ZIPに同梱されていない `outputs`/`.pt`/`.venv` の存在を保証するものではありません。
