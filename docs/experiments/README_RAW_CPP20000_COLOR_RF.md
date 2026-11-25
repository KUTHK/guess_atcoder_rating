# C++・生コード・20,000件の教師あり8色分類：TF-IDF＋Random Forest

## 目的

**Rating回帰ではなく、8色クラスの直接分類**です。

既存の C++ 限定データセット（Train 20,000件／Validation 800件／Test 800件）をそのまま使います。`src.classify_colors` の AST-Random Forest と異なり、**C++生コードそのものを TF-IDF → TruncatedSVD へ数値化して RandomForestClassifier に渡します**。AST構文解析は使いません。

| Label | Rating | 色 |
|---:|---:|---|
| 0 | 0〜399 | 灰（Gray） |
| 1 | 400〜799 | 茶（Brown） |
| 2 | 800〜1199 | 緑（Green） |
| 3 | 1200〜1599 | 水（Cyan） |
| 4 | 1600〜1999 | 青（Blue） |
| 5 | 2000〜2399 | 黄（Yellow） |
| 6 | 2400〜2799 | 橙（Orange） |
| 7 | 2800以上 | 赤（Red） |

## 1. ZIPの展開

**この実験パッチは、以前の `src.raw_cpp20000_regression` を必要としません。** 前回の「No module named src.raw_cpp20000_regression」は、この新モジュールには関係ありません。

ZIPを `skill_pipeline` ルートで展開します。ZIPの内部に `src/` フォルダが入っています。必ず `skill_pipeline/src/raw_cpp20000_color_rf.py` に配置してください。

```
skill_pipeline/
├── src/
│   └── raw_cpp20000_color_rf.py   # 今回追加する新ファイル
├── configs/
│   └── raw_cpp20000_color_rf.yaml
├── tests/
│   └── test_raw_cpp20000_color_rf.py
├── run_raw_cpp20000_color_rf_check.bat
├── run_raw_cpp20000_color_rf.bat
└── README_RAW_CPP20000_COLOR_RF.md
```

**前提となる既存ファイル**：
- `src/cluster.py`（既存のmanifestから提出コードを読む処理）
- `src/cluster_sizes.py`（既存 `study_cpp_n20000_L256__...` の選択IDを読む処理）

これらがない場合、以前のクラスタリングパッチを先に適用してください。既存の `src.classify_colors` や回帰用パッチを**書き換える必要はありません**。

ライブラリ不足の場合：

```powershell
python -m pip install numpy pandas scikit-learn scipy matplotlib pyyaml joblib
```

## 2. 動作確認（学習しない）

PowerShellで `skill_pipeline` ルートから：

```powershell
Test-Path .\src\raw_cpp20000_color_rf.py
python -m src.raw_cpp20000_color_rf --check-only
```

最初のコマンドが `True` になることを確認してください。続いて、データの件数と8色のTrain／Validation／Test分布だけを表示します。**特徴量や学習結果は作成しません。**

過去の実験が自動検出できなければ、存在するフォルダを明示してください。

```powershell
python -m src.raw_cpp20000_color_rf --check-only `
  --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
```

※ 上記のフォルダ名は以前使用した例です。ローカルに存在するものを指定してください。別の場所のC++元コードを使う場合は `--data-dir` を指定できます。

## 3. 学習（Random Forestのみ）

```powershell
.\run_raw_cpp20000_color_rf.bat
```

同等のコマンド：

```powershell
python -m src.raw_cpp20000_color_rf
```

参照先を指定する場合：

```powershell
python -m src.raw_cpp20000_color_rf `
  --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
```

今回のパッチは**RFのみ**学習します。比較対象としてTrainの最頻色を予測するDummyClassifierも出力します。BERT/CodeBERT、MLP、回帰モデルは起動しません。

## 4. 実験条件

| 項目 | 既定値 |
|---|---|
| 入力 | C++生コード全文、AST処理なし |
| クラス | 上記8色 |
| TF-IDF | 1〜2gram、最大10,000特徴、Trainのみにfit |
| SVD | 64次元、Trainのみにfit |
| 標準化 | StandardScaler、Trainのみにfit |
| 分類器 | RandomForestClassifier |
| 決定木 | 150本、最小葉サンプル数2 |
| クラス重み | `balanced_subsample` |
| train/valid/test | 20,000／800／800 |
| seed | 42 |
| 学習方法 | 1回fit、エポック指定なし |
| 評価 | Accuracy, Macro-F1（全8色）, Macro-F1（Testに出現する色のみ）, ±1色正解率, 色番号MAE |

`class_weight: balanced_subsample` は希少クラスの影響を強めるため、赤・橙などの予測が過剰になる可能性があります。検証したい場合は `configs/raw_cpp20000_color_rf.yaml` の `class_weight: none` に変更して別実験として実行してください。

TF-IDF+SVDは**生コードを文字列のままRFへ入れるわけではない**点に注意してください。RFは数値特徴量で学習します。またTF-IDFは生コード全文を用い、CodeBERTの256トークン制限を適用しません。

### 条件を比較する際の注意

- 教師ラベルはTrainのみに学習に使い、Validation・Testは学習に利用しません。
- 最大の目標はTestへの未知ユーザ汎化です。過去の既存分割を再利用し、ユーザが複数splitへ入っていないことを検証します。
- 8色のうちTestに赤色が存在しない場合、赤色のRecallは測れません。`macro_f1_all8` では赤色F1を0として含め、`macro_f1_observed` では真のクラスがTestにある色だけを平均します。両者を区別して報告してください。
- `color_mae` は色番号0〜7の平均絶対誤差であり、**RatingのMAEではありません**。
- 特徴量や木のパラメータは事前固定です。Validation指標を保存しますが、今回は最良ハイパーパラメータ探索は行いません。

## 5. 出力

```
outputs/color_raw_rf_cpp20000/<実行日時>/
  run_info.json                   # dataset_id、使用config、元データ
  label_distribution.csv
  raw_feature_pipeline.joblib    # TF-IDF + SVD + StandardScaler
  random_forest.joblib           # 学習済みRF
  majority_baseline.joblib
  comparison.csv                 # Valid/Test × RF/Baseline
  timing.json
  valid/
    random_forest/
      metrics.json
      predictions.csv
      confusion_matrix.png
      confusion_matrix.csv
      confusion_matrix_row_pct.csv
    majority/
      ...
  test/
    random_forest/
      metrics.json
      predictions.csv
      confusion_matrix.png
      confusion_matrix.csv
      confusion_matrix_row_pct.csv
    majority/
      ...
```

混同行列は **行＝実際の色、列＝予測した色**です。色帯の範囲外（例：RedがTest 0件）の行は0になります。

## 6. テスト

```powershell
python -m pytest -q tests/test_raw_cpp20000_color_rf.py
```

本パッチでは合成コードで学習・混同行列保存・全8色のラベル境界・Testデータを特徴量fitに使わないこと等を確認しています。実際の20,000件データによるRF学習は未実施です。

## 参考文献

- scikit-learn, RandomForestClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- scikit-learn, TfidfVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn, TruncatedSVD: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- scikit-learn, F1 score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
