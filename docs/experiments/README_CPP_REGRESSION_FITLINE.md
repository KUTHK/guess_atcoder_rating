# C++ Rating回帰：散布図に回帰直線を追加する修正パッチ

## 変更内容

前回の `plot_cpp_regression_raw_vs_ast.py` の **散布図のみ** を変更しました。既存のMAE/RMSE/Spearman/RMAE・サイズ別比較などの描画処理は維持します。

- 横軸：実測Rating (`Actual Rating`)
- 縦軸：予測Rating (`Predicted Rating`)
- **実線（モデル固有色）**：プロット上の800件の `(実測Rating, 予測Rating)` に最小二乗法を適用した直線 `predicted = slope * actual + intercept`
- **破線（灰色）**：理想線 `predicted = actual`（y=x）
- 点の色はモデル固有色を維持し、RawとASTも同じモデルは同じ色を使用
- 図の凡例に、推定した傾きと切片を表示
- `scatter_regression_lines.csv` に、全24条件の傾き・切片を出力
- モデルの学習や予測の再計算は行いません

**注意：描画した最小二乗回帰直線は、Test予測結果の傾向を可視化するための補助線です。既存のBERT等のモデル自体を再学習・線形回帰で置換したものではありません。**

## インストール

ZIP内のファイルを `D:\university\TakataLab\research\skill_pipeline`（プロジェクトルート）に展開し、既存の `plot_cpp_regression_raw_vs_ast.py` と `run_plot_cpp_regression_raw_vs_ast.bat` を上書きします。

PowerShellでZIPがある場所を確認してください。たとえばダウンロードフォルダの場合：

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\skill_pipeline_cpp_regression_fitlines_patch.zip" -DestinationPath . -Force
```

必要なライブラリは `numpy`, `matplotlib` です。

## 実行

プロジェクトルートから：

```powershell
.\run_plot_cpp_regression_raw_vs_ast.bat
```

または：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source .
```

`outputs` がローカルにない場合は、実験結果ZIPを明示指定します。

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source ".\analysis_results.zip"
```

20,000件だけの再描画：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --sizes 20000
```

新しい保存先にしたい場合：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --out .\plots_cpp_regression_fitlines
```

デフォルトの保存先は、前回と同じ `plots_cpp_regression_raw_ast_separate/` です。既存の散布図PNGを上書きします。

## 重要な個別ファイル

```text
plots_cpp_regression_raw_ast_separate/
├── scatter_regression_lines.csv        # 傾き・切片（全24条件）
├── raw/
│   ├── models/
│   │   ├── bert/n20000/actual_vs_predicted.png
│   │   ├── codebert/n20000/actual_vs_predicted.png
│   │   ├── random_forest/n20000/actual_vs_predicted.png
│   │   └── ridge/n20000/actual_vs_predicted.png
│   └── overview/scatter_4models_n20000.png
└── ast/
    └── （rawと同じ構成）
```

各モデルの `n6000`, `n12000`, `n20000` の散布図すべてに回帰直線を表示します。

## 動作確認

2026-11-18時点でアップロード済み `analysis_results(7).zip` に対し、**Raw 63枚 + AST 63枚 = 126枚のPNG**、傾き・切片を記録したCSVを正常生成しました。`test_plot_cpp_regression_raw_vs_ast.py` は **10 tests passed**。Windows実機での実行は未確認です。
