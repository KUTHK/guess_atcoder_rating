# C++の生コード：Ridge回帰・Random Forest回帰 × 6,000／12,000／20,000件

以前の `skill_pipeline` の学習データ選択を再利用し、**AtCoder Ratingの連続値を予測する教師あり回帰**を6条件実行します。8色分類・灰色/非灰色の2値分類・K-meansクラスタリングではありません。

## 固定条件

| 項目 | 設定 |
|---|---|
| 入力言語 | C++のみ（各提出のlanguageを検査） |
| コンテスト | 以前のC++ study（通常ABC050〜ABC149） |
| Train | 6,000件、12,000件、20,000件 |
| Validation/Test | **各800件で固定**。3条件の提出ID集合とRating教師値が完全一致しない場合は実行を中止 |
| 特徴 | 元のC++ソース全文 → TF-IDF（uni/bi-gram）→ TruncatedSVD（128次元）→ StandardScaler |
| 回帰器 | **Ridge(alpha=10)** と **RandomForestRegressor(160本, min_samples_leaf=2)** |
| Rating目的変数 | Trainの平均と標準偏差で標準化して回帰、予測後に元のRatingへ戻す |
| 評価 | Test MAE（主指標）、RMSE、Spearman、相対MAE（RMAE） |
| 乱数Seed | 42 |

`TruncatedSVD` までの特徴抽出器は、**各Trainサイズで独立にTrainだけを使ってfit**します。Validation・Testはtransformのみです。RidgeとRandom Forestは同じサイズにおいて**同じ特徴行列を共有**します。20,000件の旧実験と同じ前処理と回帰モデル設定を使用しています。

> 入力長256（L256）は**既存の学習データ選択の識別用**です。TF-IDFはC++コード全文を処理します。256トークンで入力を切り捨てるCodeBERTと条件が異なる点に注意してください。

## セットアップ

今回のZIPを `skill_pipeline/` のルートに展開してください。ファイル構成：

```text
skill_pipeline/
  src/raw_cpp_sizes_regression.py         # 今回の3サイズ比較用
  src/raw_cpp20000_regression.py         # 前回の共通TF-IDF/SVD・回帰コード（内容は元パッチと同じ）
  configs/raw_cpp_sizes_regression.yaml
  run_raw_cpp_sizes_check.bat
  run_raw_cpp_sizes_all.bat
  run_raw_cpp_sizes_ridge.bat
  run_raw_cpp_sizes_rf.bat
  tests/test_raw_cpp_sizes_regression.py
  README_RAW_CPP_SIZES_REGRESSION.md
```

**必要な既存ファイル**：`src/cluster.py` と `src/cluster_sizes.py`。後者は以前の3サイズクラスタリング比較パッチで追加したものです。元の `manifest`、`sample_ids_file`、スクレイピングしたソースコードも保持しておいてください。**再スクレイピング・manifest再生成・分割再生成は不要**です。

以前の `src/raw_cpp20000_regression.py` に独自修正を加えている場合は、ZIP展開で上書きしないようバックアップしてください。ZIP内のものは以前配布した20,000件回帰版と同一です。

依存パッケージに不足があれば、仮想環境（`.venv`）を有効にした状態で：

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib pyyaml
```

## 実行手順

### 1. 参照データと固定Testの確認（学習なし）

```powershell
.\run_raw_cpp_sizes_check.bat
```

以下を検証してからモデルを学習します。

- Train件数がそれぞれ6,000／12,000／20,000であること
- Validation・Testがどの条件でも800件で、**提出ID集合およびRating教師値が同じ**であること
- Train/Validation/Test間の提出重複およびユーザ重複がないこと
- コード言語がC++であること、元コードファイルが存在すること
- Trainサイズが入れ子（6,000⊆12,000⊆20,000）かどうか（非入れ子なら警告）

`--check-only` 時はTF-IDFのfit・モデル学習・新しい出力フォルダ作成は行いません。

### 2. RidgeとRandom Forestの全6条件を実行

```powershell
.\run_raw_cpp_sizes_all.bat
```

Random Forestのみ3サイズを実行したい場合：

```powershell
.\run_raw_cpp_sizes_rf.bat
```

Ridgeのみ3サイズを実行したい場合：

```powershell
.\run_raw_cpp_sizes_ridge.bat
```

Pythonからの実行：

```powershell
python -m src.raw_cpp_sizes_regression --check-only
python -m src.raw_cpp_sizes_regression --methods ridge random_forest
python -m src.raw_cpp_sizes_regression --methods random_forest
```

### 3. 同じ結果フォルダにモデルを追加

標準では毎回新しい実行日時のフォルダが作られます。別々に実行する場合は、同じ `--output-dir` を指定すると**すでに完了したモデルとTrain別特徴キャッシュを再利用**できます。

```powershell
.\run_raw_cpp_sizes_rf.bat --output-dir .\outputs\raw_cpp_sizes_regression\cpp_size_comp
.\run_raw_cpp_sizes_ridge.bat --output-dir .\outputs\raw_cpp_sizes_regression\cpp_size_comp
```

同じ結果フォルダに**異なるデータ選択や設定**を混在させようとした場合は、安全のため停止します。途中でモデル学習に失敗して不完全なモデルフォルダが残った場合も自動上書きしません。

### 4. 既存のstudy実験を自動検出できない場合

`outputs/study_cpp_n6000_L256__codebert_raw/<実行日時>/run_info.json` などを、次の3オプションで指定できます。実行日時は実際のフォルダ名に置き換えてください。

```powershell
python -m src.raw_cpp_sizes_regression --check-only `
    --run-dir-6000  ".\outputs\study_cpp_n6000_L256__codebert_raw\<実行日時>" `
    --run-dir-12000 ".\outputs\study_cpp_n12000_L256__codebert_raw\<実行日時>" `
    --run-dir-20000 ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
```

コード実体のパスが自動解決できない場合は `--data-dir '..\scraping\AtCoderScraping\data'` などを指定してください。

## 出力

```text
outputs/raw_cpp_sizes_regression/<実行日時>/
  run_info.json                         # データセットID、manifest署名、提出ID署名、設定
  comparison.csv                        # 6条件 + 平均値・中央値ベースライン（6行）= 計12行
  comparison_test_mae.png               # 6k/12k/20k x Ridge / RandomForest
  comparison_test_rmse.png
  comparison_test_spearman.png
  n6000/
    _features/                          # 6k TrainだけでfitしたTF-IDF/SVD/Scaler
      train.npy, valid.npy, test.npy, feature_pipeline.joblib
    ridge/
      best_model.joblib, metrics.json, predictions.csv, rating_scatter.png
    random_forest/
      best_model.joblib, metrics.json, predictions.csv, rating_scatter.png
  n12000/
    _features/ ...
    ridge/ ...
    random_forest/ ...
  n20000/
    _features/ ...
    ridge/ ...
    random_forest/ ...
```

`comparison.csv` の `model`, `train_size`, `test_mae` が主な比較列です。`predictions.csv` は各Test提出のID・ユーザ・実Rating・予測Rating・絶対誤差を保存します。既存の `outputs/` の回帰・8色分類・クラスタリングは変更しません。

## 注意点

- 以前の**AST統計量＋Ridge/RF**実験と比較できますが、特徴表現の違いだけでなく、前処理・モデルハイパーパラメータも異なる可能性があるため、そのまま「AST変換の純粋な効果」とは解釈できません。
- 3サイズのTrain選択が入れ子でない場合は、データ量だけでなくサンプル構成も変わることを結果に記載してください。
- Testに同一ユーザの複数提出が含まれるため、統計的な信頼区間を付ける場合はユーザ単位のリサンプリングを検討してください。
- 同じ入力を再度パイプラインに通しても、同じハイパーパラメータ・Seedでの比較はできますが、TruncatedSVDや並列RandomForestのライブラリバージョン差により完全なビット単位再現は保証できません。

## テスト

```powershell
python -m pytest -q tests/test_raw_cpp_sizes_regression.py
```

## 参考

- scikit-learn [`Ridge`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- scikit-learn [`RandomForestRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- scikit-learn [`TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- scikit-learn [`TruncatedSVD`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
