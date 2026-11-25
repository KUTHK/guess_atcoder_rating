# C++生コード・20,000件・8色分類：4モデル比較グラフ

`analysis_results(7).zip` に含まれている**学習済みの実験結果**から、BERT／CodeBERT／Random Forest／ロジスティック回帰の比較グラフを作成するPythonスクリプトです。**新たな学習は実施しません。**

## 比較条件

- **タスク**：AtCoderのRatingから定義された8色を教師ラベルとする教師あり分類（Ratingの回帰ではありません）
- **データ**：C++生コード、Train 20,000件、Validation 800件、Test 800件
- **BERT**：`color_classification/<run>/bert/`、生コード入力、最大256トークン
- **CodeBERT**：`color_classification/<run>/codebert/`、生コード入力、最大256トークン
- **Random Forest**：`color_raw_rf_cpp20000/<run>/test/random_forest/`、生コードのTF-IDF→SVD特徴量
- **ロジスティック回帰**：`color_classification/<run>/tfidf_logreg/`、生コードのTF-IDF系特徴量
- **色の順序**：Gray（灰）／Brown（茶）／Green（緑）／Cyan（水）／Blue（青）／Yellow（黄）／Orange（橙）／Red（赤）

## 使い方（既存のskill_pipelineに配置する場合）

`plot_cpp20000_8color_four_models.py` と `run_plot_cpp20000_8color_four_models.bat` を `skill_pipeline/` の直下にコピーします。

PowerShellから：

```powershell
.\run_plot_cpp20000_8color_four_models.bat
```

または、Pythonコマンドで：

```powershell
python .\plot_cpp20000_8color_four_models.py --source .
```

実験結果のZIPから直接グラフを作る場合（ZIPに結果が存在すれば展開不要）：

```powershell
python .\plot_cpp20000_8color_four_models.py --source ".\analysis_results.zip"
```

別名のZIPの場合は `--source` にそのパスを指定してください。保存先は `plots_cpp20000_8color_four_models/` で、変更する場合は `--out` が使用できます。

```powershell
python .\plot_cpp20000_8color_four_models.py --source ".\analysis_results.zip" --out ".\outputs\my_four_model_plots"
```

必要な依存ライブラリ：

```powershell
python -m pip install numpy matplotlib
```

## 出力

| ファイル | 意味 |
|---|---|
| `01_accuracy_macro_f1.png` | 4モデルのAccuracy・Macro-F1 |
| `02_per_color_f1.png` | 8色それぞれのF1-score |
| `03_confusion_matrices_counts.png` | モデル別混同行列（件数、2×2） |
| `04_confusion_matrices_percent.png` | モデル別混同行列（正解色ごとの割合、2×2） |
| `05_actual_vs_predicted_counts.png` | 正解色と各モデルの予測色の件数 |
| `06_per_color_recall.png` | 色ごとのRecall |
| `07_color_rank_error.png` | 色順位の絶対誤差の分布 |
| `08_split_distribution.png` | Train／Valid／Testの色分布 |
| `metrics_summary.csv` | 4モデルの集計数値 |
| `per_color_metrics.csv` | 各色のPrecision／Recall／F1 |
| `aligned_test_predictions.csv` | 同じ800提出における4モデルの予測一覧 |
| `SOURCE_INFO.json` | 実際に使用した実験RunとデータセットID |

## 入力の一致検証

スクリプトは以下を自動で検証し、一致しなければエラーで停止します。

1. Train=20,000、Valid=800、Test=800。
2. 4モデルが同じ `dataset_id` を参照していること。
3. Test 800件の `sample_id`、順序、真の色が4モデルすべてで完全一致すること。
4. 予測を再集計したAccuracyとMacro-F1（全8色）が保存済み指標と一致すること。
5. 色番号が0～7であり、色名とも一致すること。

このため、誤って**混合言語・6,000件**のBERT結果と**C++・20,000件**のRandom Forest結果を比較することを防ぎます。

## 提供ZIPを使用した際の採用Run

- 3モデル（BERT／CodeBERT／ロジスティック回帰）：`outputs/color_classification/20261117_200117_360050/`
- 生コードRandom Forest：`outputs/color_raw_rf_cpp20000/20261118_053850_096831/`
- 共通データセットID：`62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4`

| モデル | Test Accuracy | Test Macro-F1（8色） |
|---|---:|---:|
| BERT | 0.26625 | 0.1749440 |
| CodeBERT | 0.28250 | 0.1866491 |
| Random Forest（生コード） | 0.28000 | 0.1614027 |
| ロジスティック回帰（生コード） | 0.19250 | 0.1567175 |

**注意**：TestのOrangeは9件、Redは1件です。希少クラスのPrecision／RecallやMacro-F1を解釈する際は、このサンプル数の少なさを考慮してください。また、BERT系と非Transformer系では入力のトークン制限・特徴量や学習方式が異なり、結果差の原因をモデル構造だけに限定することはできません。

## テスト

```powershell
python -m unittest discover -s tests -v
```

テストでは、モデル間の提出ID不一致、データセットID不一致、重複ID、C++以外の混入、Windows形式ZIPパスなどをチェックします。
