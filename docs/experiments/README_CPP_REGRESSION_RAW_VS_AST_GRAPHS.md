# C++ Rating 回帰：生コード vs AST 比較グラフ

## 概要

AtCoder の **Rating（連続値）回帰**について、すでに保存されている実験結果を可視化するスクリプトです。再学習は行いません。

- 入力表現：**生コード（Raw source）**、**AST**
- モデル：**BERT・CodeBERT・Random Forest・Ridge**
- Train：**6,000／12,000／20,000件**
- Test：すべての条件で同じ **800件**の提出
- 評価：**MAE・RMSE・Spearman相関・RMAE**

**注意：** Ridge はロジスティック回帰の代わりとなる回帰モデルです（ロジスティック回帰は分類用）。AST はモデルによって異なる特徴表現を使用します。BERT／CodeBERT には AST ノード列（最大256トークン）、Random Forest／Ridge には AST 統計量が入力されています。Random Forest／Ridge の生コード版は TF-IDF＋SVD（128次元）です。純粋に「AST変換だけ」の効果を示す比較ではありません。

## ファイルの置き場所と実行方法

`skill_pipeline` のルートに、次の2ファイルを置いてください。

```text
skill_pipeline/
├── plot_cpp_regression_raw_vs_ast.py
├── run_plot_cpp_regression_raw_vs_ast.bat
├── outputs/
│   ├── raw_cpp_sizes_regression/
│   └── study_cpp_n20000_.../
└── ...
```

PowerShell から以下を実行します。

```powershell
.\run_plot_cpp_regression_raw_vs_ast.bat
```

または、直接 Python を実行します。

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source .
```

`analysis_results.zip` を直接指定したい場合は、ZIPを展開する必要はありません。

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source ".\analysis_results.zip"
```

ユーザーが提供したZIPと同じようにWindowsで作成した、メンバー名に `\` を含むZIPにも対応しています。

20,000件だけを作りたい場合：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --sizes 20000
```

別の出力先へ保存：

```powershell
python .\plot_cpp_regression_raw_vs_ast.py --source . --out .\plots_regression_new
```

`--source` は **プロジェクトのルート／`outputs` フォルダ／ZIP** を指定できます。パスに空白がある場合は引用符で囲んでください。

必要なPythonライブラリ：

```powershell
python -m pip install numpy matplotlib
```

## 生成ファイル

デフォルトの出力先：`plots_cpp_regression_raw_vs_ast/`

```text
plots_cpp_regression_raw_vs_ast/
├── 01_test_mae_n20000.png
├── 02_test_rmse_n20000.png
├── 03_test_spearman_n20000.png
├── 04_test_rmae_n20000.png
├── 05_mae_by_train_size.png
├── 06_rmse_by_train_size.png
├── 07_spearman_by_train_size.png
├── 08_rmae_by_train_size.png
├── 09_raw_mae_by_train_size.png
├── 10_ast_mae_by_train_size.png
├── 13_mae_raw_minus_ast_n20000.png
├── 14_scatter_all_models_n20000.png
├── 15_absolute_error_boxplot_n20000.png
├── 16_mae_by_rating_band_n20000.png
├── metrics_summary.csv              # 全24条件
├── comparison_n20000.csv            # 4モデル・Raw/AST比較
├── mae_by_rating_band_n20000.csv
└── individual/
    ├── n6000/
    │   ├── raw/
    │   └── ast/
    ├── n12000/
    │   ├── raw/
    │   └── ast/
    └── n20000/
        ├── raw/
        │   ├── bert/actual_vs_predicted.png
        │   ├── bert/prediction_error_histogram.png
        │   ├── codebert/...
        │   ├── random_forest/...
        │   └── ridge/...
        └── ast/...
```

**合計46枚のPNGと3個のCSV** が生成されます（3サイズを指定した場合）。モデルごとに、すべてのTrainサイズで予測Ratingの散布図を、20,000件では予測誤差のヒストグラムも個別出力します。

## 指標

- **MAE**：\(\frac{1}{N}\sum_i|y_i-\hat y_i|\)。単位はRatingポイント。小さいほど良好。
- **RMSE**：\(\sqrt{\frac{1}{N}\sum_i(y_i-\hat y_i)^2}\)。大きい誤差を重視。小さいほど良好。
- **Spearman相関**：Ratingの順位の単調関係を示す指標。大きいほど良好。
- **RMAE**：\(\mathrm{MAE}(モデル,Test) / \mathrm{MAE}(Train中央値予測,Test)\)。今回は `raw_cpp_sizes_regression` の `median_baseline` のTest MAEを分母に採用。Trainサイズに応じて定数が異なります。**前回のRMAE損失で学習した25epoch CodeBERTは比較に含めず、標準の既存回帰実験だけを比較**します。

このコードでは、**ZIPやフォルダからCSV・JSONを読み込んでグラフを生成**するだけです。元のデータファイルは変更されません。実験の `dataset_id`、Testの提出ID、正解Ratingが一致しない場合は実行を中止し、混在を防ぎます。画像は一度メモリ上に生成してから保存します（WindowsのMatplotlibパス由来の保存不具合を避ける目的）。

## データ検証

ユーザー提供の `analysis_results(7).zip` で以下を確認しています。

1. 24条件すべての `metrics.json` と `predictions.csv` の読み込み
2. CSVから再計算したMAE・RMSEとJSON値の一致
3. 24条件で同一Test提出800件、同じ正解Rating
4. すべてのグラフとCSVを実データで生成
5. 合成データによるUnit Test 5件成功

確認したTrain 20,000件の Test MAE：

| モデル | Raw | AST |
| --- | ---: | ---: |
| BERT | 433.19 | 431.62 |
| CodeBERT | 421.41 | 425.42 |
| Random Forest | 417.68 | 426.54 |
| Ridge | 410.04 | 444.80 |

**解釈上の注意**：実験はTest 800件1セットの結果であり、複数シードや信頼区間による有意性の検証は行っていません。Ratingが極端に高い色はサンプル数が非常に少ないため、色別MAEは特に注意して解釈してください。すべての実験でC++のみを使用していますが、各モデルの前処理とハイパーパラメータは必ずしも同じではありません。
