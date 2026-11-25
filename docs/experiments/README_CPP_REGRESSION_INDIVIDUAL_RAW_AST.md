# C++ Rating回帰：Raw / ASTを別々に可視化するグラフ作成パッチ

## 概要

保存済みのC++ AtCoder Rating回帰実験の出力（`metrics.json`、`predictions.csv`）からグラフを再生成します。**モデルの再学習は不要**です。

- 入力表現：**Raw（C++生コード）とASTを完全に別のフォルダ／グラフとして出力**
- モデル：**BERT、CodeBERT、Random Forest、Ridge回帰**
- Train件数：**6,000・12,000・20,000件**（Testは共通800件）
- 指標：**MAE、RMSE、Spearman相関、RMAE**
- 同じモデルは**どのグラフでも同じ色**（RawとASTでも共通）
- モデル別・学習サイズ別の**散布図**と**誤差ヒストグラム**を個別保存
- モデル別の**4指標の学習サイズ推移**もそれぞれPNGを保存

### モデルの固定色

| モデル | 色 | HEX |
| --- | --- | --- |
| BERT | 青 | `#3168C5` |
| CodeBERT | 橙 | `#E37C32` |
| Random Forest | 緑 | `#14957A` |
| Ridge | 紫 | `#925BB5` |

同じモデルの棒グラフ・折れ線・散布図・誤差分布はすべて同色で統一します。

## セットアップと実行（Windows / PowerShell）

コードだけのZIPを `skill_pipeline` 直下に展開し、次の2ファイルをプロジェクト直下に配置してください。

```text
skill_pipeline/
├── plot_cpp_regression_raw_vs_ast.py
├── run_plot_cpp_regression_raw_vs_ast.bat
└── outputs/
```

必要なライブラリ：

```powershell
python -m pip install numpy matplotlib
```

### BATを実行

```powershell
.\run_plot_cpp_regression_raw_vs_ast.bat
```

### Pythonから直接実行

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source .
```

結果ZIPを直接指定する場合（展開不要）：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source ".\analysis_results.zip"
```

20,000件のみを描画したい場合：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --sizes 20000
```

出力先を変更したい場合：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --out .\my_regression_plots
```

## 生成先とディレクトリ構造

既存の旧グラフと混ざらないように、デフォルト出力先を**新規フォルダ** `plots_cpp_regression_raw_ast_separate/` に変更しました。

```text
plots_cpp_regression_raw_ast_separate/
├── model_colors.json
├── metrics_summary.csv                       # 24条件の指標
├── comparison_n20000.csv                     # Raw / AST数値比較
├── raw/                                      # Raw専用グラフ 63枚
│   ├── metrics_summary.csv
│   ├── metric_comparisons/
│   │   ├── n6000/{mae,rmse,spearman,rmae}.png
│   │   ├── n12000/{mae,rmse,spearman,rmae}.png
│   │   └── n20000/{mae,rmse,spearman,rmae}.png
│   ├── trends/{mae,rmse,spearman,rmae}_by_train_size.png
│   ├── models/
│   │   ├── bert/
│   │   │   ├── mae_by_train_size.png
│   │   │   ├── rmse_by_train_size.png
│   │   │   ├── spearman_by_train_size.png
│   │   │   ├── rmae_by_train_size.png
│   │   │   ├── n6000/{actual_vs_predicted,prediction_error_histogram}.png
│   │   │   ├── n12000/{actual_vs_predicted,prediction_error_histogram}.png
│   │   │   └── n20000/{actual_vs_predicted,prediction_error_histogram,mae_by_rating_color}.png
│   │   ├── codebert/...
│   │   ├── random_forest/...
│   │   └── ridge/...
│   ├── overview/
│   │   ├── scatter_4models_n20000.png
│   │   ├── absolute_error_boxplot_n20000.png
│   │   └── mae_by_rating_color_n20000.png
│   └── mae_by_rating_color_n20000.csv
└── ast/                                      # AST専用グラフ 63枚
    ├── metric_comparisons/...
    ├── trends/...
    ├── models/{bert,codebert,random_forest,ridge}/...
    └── overview/...
```

**合計126枚のPNG**（両表現・3サイズすべてを指定した場合）。比較図と個別図は常に別ファイルです。`raw/` 内にASTの系列を重ねたり、その逆を行ったりしません。モデル別のトレンドグラフに含まれる系列は、そのモデル・その入力表現の1本だけです。

## データの扱いと比較上の注意

- 評価用Testデータと各実験のデータセットIDが同じことを検証します。異なる場合は停止します。
- 既存の数値・予測CSVを読み込むだけで、元データは変更しません。
- **RMAE** はTrain中央値Baselineを用いる既存の定義です。今回の描画では、過去のCodeBERT RMAE損失による追加実験は含めません。
- BERT / CodeBERT のASTはASTノード列、Random Forest / RidgeのASTはAST統計量を使用しており、同じ「AST」でも入力表現は統一されていません。
- 高レート帯はTestの標本数が少ないため、色帯別MAEは慎重に解釈してください。

## 動作確認

添付実験結果 `analysis_results(7).zip` を用い、全24条件を照合し、Raw 63枚 / AST 63枚の全126枚が生成できることを確認しました。追加した単体テストを含む7件に成功しています。PNGはメモリ上でレンダリングしてから保存し、従来のWindows保存時の不具合を抑制しています（Windows実機での実行は未検証）。
