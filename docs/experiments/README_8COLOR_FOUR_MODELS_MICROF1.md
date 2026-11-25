# C++生コード／Train 20,000件／8色分類：4モデル評価グラフ（Micro-F1追加版）

既存の **BERT、CodeBERT、生コードRandom Forest、生コードTF-IDFロジスティック回帰**の結果を読み込み、グラフ化します。**再学習は行いません。**

## 変更点

1. Accuracy、Macro-F1（全8クラス平均）、Micro-F1を **1枚の比較図**にまとめ、さらに **各指標の独立した比較グラフを3枚** 出力します。
2. 4モデルそれぞれの8×8混同行列を **件数** と **正解色ごとの行正規化（％）** で個別出力します（PNG計8枚・CSV計8枚）。
3. `metrics_summary.csv` に `micro_f1` 列を追加します。
4. 以前の4モデル横並びの混同行列、色別F1、Recall、予測分布、色帯誤差、データ分布も引き続き出力します。
5. BATのパス指定は `--source "."` を用い、Windowsの末尾バックスラッシュ＋ダブルクォートによる不具合を回避します。

## 設置と実行

ZIP内の `plot_cpp20000_8color_four_models.py` と `run_plot_cpp20000_8color_four_models.bat` を、以下のように `skill_pipeline/` のルートにコピー（以前の同名ファイルは上書き）します。

```text
skill_pipeline/
├── plot_cpp20000_8color_four_models.py
├── run_plot_cpp20000_8color_four_models.bat
└── outputs/
    ├── color_classification/
    └── color_raw_rf_cpp20000/
```

PowerShellで：

```powershell
.\run_plot_cpp20000_8color_four_models.bat
```

または：

```powershell
python .\plot_cpp20000_8color_four_models.py --source .
```

結果をZIPのまま渡すこともできます。

```powershell
python .\plot_cpp20000_8color_four_models.py --source ".\analysis_results.zip"
```

出力先を変更する場合：

```powershell
python .\plot_cpp20000_8color_four_models.py --source . --out .\plots_custom --dpi 200
```

依存：`numpy`、`matplotlib`（例：`python -m pip install numpy matplotlib`）。

## 出力先

デフォルトで `skill_pipeline/plots_cpp20000_8color_four_models/` に出力されます。

```text
plots_cpp20000_8color_four_models/
├── 01_accuracy_macro_micro_f1.png     # 3指標・4モデルの比較
├── 02_per_color_f1.png                # 8色別F1
├── 03_confusion_matrices_counts.png   # 4モデル横並び混同行列・件数
├── 04_confusion_matrices_percent.png  # 4モデル横並び混同行列・行％
├── 05_actual_vs_predicted_counts.png
├── 06_per_color_recall.png
├── 07_color_rank_error.png
├── 08_split_distribution.png
├── 09_accuracy_only.png              # Accuracy単独比較
├── 10_macro_f1_only.png              # Macro-F1単独比較
├── 11_micro_f1_only.png              # Micro-F1単独比較
├── metrics_summary.csv               # Micro-F1列を含む
├── per_color_metrics.csv
├── aligned_test_predictions.csv
├── SOURCE_INFO.json
└── confusion_matrices/
    ├── bert_counts.png
    ├── bert_counts.csv
    ├── bert_row_percent.png
    ├── bert_row_percent.csv
    ├── codebert_counts.png
    ├── codebert_counts.csv
    ├── codebert_row_percent.png
    ├── codebert_row_percent.csv
    ├── random_forest_counts.png
    ├── random_forest_counts.csv
    ├── random_forest_row_percent.png
    ├── random_forest_row_percent.csv
    ├── tfidf_logreg_counts.png
    ├── tfidf_logreg_counts.csv
    ├── tfidf_logreg_row_percent.png
    └── tfidf_logreg_row_percent.csv
```

**総計：PNG 19枚、CSV 11個、JSON 1個。**

混同行列の**縦軸は実際の色、横軸は予測色**です。行正規化版はその色のTest件数を分母にした割合で、各行の合計が約100%になります。

## 実データで確認した評価値

| モデル | Test Accuracy | Macro-F1（8色） | Micro-F1 |
|---|---:|---:|---:|
| BERT | 0.26625 | 0.1749440 | 0.26625 |
| CodeBERT | 0.28250 | 0.1866491 | 0.28250 |
| Random Forest（生コード） | 0.28000 | 0.1614027 | 0.28000 |
| ロジスティック回帰（生コード） | 0.19250 | 0.1567175 | 0.19250 |

**Micro-F1 = Accuracyになる理由**：このタスクでは各提出は8色のうち必ず1色のみを持ち、予測も1色のみです。全クラスで真陽性・偽陽性・偽陰性を合計すると、Micro-PrecisionとMicro-Recallはともに正解数／総件数になり、Micro-F1もAccuracyと一致します。

Macro-F1は各クラスのF1を等しい重みで平均し、8色を欠けなく評価します。橙9件、赤1件というTestデータの偏りに注意してください。

## 出典の自動照合

- Train 20,000件、Valid/Test各800件
- `dataset_id` が4モデル共通
- `sample_id` と正解ラベルの完全一致
- `metrics.json` のAccuracy・Macro-F1と予測CSVからの再集計の一致
- 入力はC++生コード（AST系モデルは採用しない）

提供された `analysis_results(7).zip` に対して、3モデルは `color_classification/20261117_200117_360050`、Random Forestは `color_raw_rf_cpp20000/20261118_053850_096831` の結果を採用しました。

## テスト

ZIP内のテスト用ファイルを使う場合：

```powershell
python -m unittest discover -s tests -p "test_plot_cpp20000_8color_microf1.py" -v
```

9件のテストでは、Micro-F1の定義、混同行列の個別出力、データセットの不一致の検出などを検証しています。
