# 生コードの回帰：C++ 20,000件 × TF-IDF＋Ridge／MLP／Random Forest

## 目的・比較条件

元のC++提出コードから**AtCoder Rating（連続値）**を直接予測し、以下の3モデルの **Test MAE** を比較します。

| 条件 | 設定 |
|---|---|
| 言語 | C++のみ |
| コンテスト | 既存C++ studyのABC050〜ABC149 |
| Train / Valid / Test | **20,000 / 800 / 800**（以前と同一sample_id） |
| 事前特徴化 | **生コード → TF-IDF (uni+bi-gram) → TruncatedSVD（128次元） → StandardScaler** |
| 回帰器 | **Ridge / MLP / Random Forest** |
| 目的変数 | 実AtCoder Rating（連続値） |
| 主評価 | MAE（Ratingポイント、小さいほど良い） |
| その他評価 | RMSE、Spearman相関、RMAE |
| 乱数Seed | 42 |
| MLP学習 | **25エポック固定**、Early Stoppingなし。Validation MAEが最小のエポックを採用 |
| 他のモデル | Ridge/Random Forestは一括fit（epoch概念なし） |

**重要：これは回帰です。** 8色分類や灰/非灰の2値分類でも、K-meansクラスタリングでもありません。

比較の公平性のため、3モデルが**同じTF-IDF＋SVD特徴量**を使います。TF-IDF/SVD/標準化は**Trainだけでfit**して、Valid/Testはtransformだけします。Ratingの平均・標準偏差もTrainだけから求め、標準化したRatingで学習してからRatingポイントへ戻して評価します。

> TF-IDFの入力は**元のC++コード全文**であり、CodeBERTのように256トークンで切り捨てません。`max_length: 256` は以前のC++データセットの選択名（L256）を特定するための値です。CodeBERTのMAEとの比較はできますが、入力可能な情報量が同一ではない点は研究報告に明記してください。

## ZIPの中身

```
src/raw_cpp20000_regression.py
configs/raw_cpp20000_regression.yaml
run_raw_cpp20000_check.bat
run_raw_cpp20000_all.bat
tests/test_raw_cpp20000_regression.py
README_RAW_CPP20000_REGRESSION.md
```

新規ファイルのみなので、既存の回帰やBERT実験を変更しません。これらを `skill_pipeline` のルートで展開します。

### 既存コードの前提

以前のクラスタリング比較パッチで追加した以下のコードを再利用します。

```
src/cluster.py
src/cluster_sizes.py
```

利用するのは `src.cluster` の `code_dir` / `fetch_records` と、`src.cluster_sizes` の `load_reference` だけです。**再スクレイピングもmanifest再生成もありません。**

必要なパッケージが不足していれば、`.venv` を有効にしたうえで：

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib pyyaml
```

**`python` が `.venv` と一致しているか**を確認するには：

```powershell
python -c "import sys; print(sys.executable)"
```

## 実行方法

PowerShellで `skill_pipeline` ディレクトリに移動します。

### 1. 入力確認（学習なし）

```powershell
.\run_raw_cpp20000_check.bat
```

成功時は、次の項目が表示されます。

```
EXPERIMENT: C++20k raw code, TF-IDF+TruncatedSVD, Ridge/MLP/RandomForest
  dataset_id: 62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4
  samples: {'train': 20000, 'valid': 800, 'test': 800}
  train Rating mean=... median=... std=...
  test mean-baseline MAE=...
CHECK ONLY: no model training or result writing
```

このチェック時点では**モデルは学習しません**。以前の20,000件の選択が存在することと、ユーザがSplitをまたがないこと、C++だけであること、コードファイルが存在することを検証します。

### 2. 全3モデルを学習・評価

```powershell
.\run_raw_cpp20000_all.bat
```

これだけでRidge、MLP、Random Forestを順に学習し、Test評価を行います。

Pythonから任意のモデルのみ実行したい場合：

```powershell
python -m src.raw_cpp20000_regression --methods ridge
python -m src.raw_cpp20000_regression --methods mlp
python -m src.raw_cpp20000_regression --methods random_forest
```

### 3. 元の20,000件実験を自動で見つけられない場合

ユーザの過去の実行ログにあったC++20k・CodeBERT生コード実験のフォルダを使えます。

```powershell
python -m src.raw_cpp20000_regression `
  --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037" `
  --check-only
```

同じ `--run-dir` を、学習コマンドにも指定してください。

C++コードの実体パスが異なる場合は、`--data-dir` で指定できます。

```powershell
.\run_raw_cpp20000_all.bat --data-dir "..\scraping\AtCoderScraping\data"
```

### 4. 同じ場所へモデルを追加したい場合

デフォルトでは実行のたび新しい日時フォルダができます。`--output-dir` を固定すれば、TF-IDF/SVD特徴量と完了済みモデルの評価を再利用できます。

```powershell
python -m src.raw_cpp20000_regression --methods ridge `
  --output-dir outputs\raw_cpp20000_regression\cpp20k
python -m src.raw_cpp20000_regression --methods mlp random_forest `
  --output-dir outputs\raw_cpp20000_regression\cpp20k
```

設定・選択IDが変わった場合は、既存キャッシュを混ぜないよう停止します。途中で学習失敗したモデルの出力フォルダが残っている場合も、そのモデルを自動上書きしません。

## 出力ファイル

```
outputs/raw_cpp20000_regression/<実行日時>/
  run_info.json
  comparison.csv                # ベースライン2種 + 3回帰モデル
  comparison_mae.png
  _features/
    train.npy
    valid.npy
    test.npy
    feature_pipeline.joblib     # TF-IDF、SVD、Scaler（Trainでfit）
  ridge/
    best_model.joblib
    predictions.csv
    metrics.json
    rating_scatter.png
  mlp/
    best_model.joblib
    history.csv
    learning_curves.png
    predictions.csv
    metrics.json
    rating_scatter.png
  random_forest/
    best_model.joblib
    predictions.csv
    metrics.json
    rating_scatter.png
```

`predictions.csv` は `sample_id, user_id, problem_id, actual_rating, predicted_rating, absolute_error` の列を持ち、**Test 800件**の各予測を確認できます。`comparison.csv` はモデル別のValidation/Test MAE、RMSE、Spearman、RMAE、実行時間を含みます。

## 既存のAST実験との比較上の注意

既存のAST統計量モデル（同じC++20k・Test 800）には、参考値として以下のTest MAEがありました。

| 既存の特徴・モデル | Test MAE |
|---|---:|
| AST統計量＋Ridge | 444.80 |
| AST統計量＋MLP | 446.31 |
| AST統計量＋Random Forest | 426.54 |

今回の生コード版の数値は**まだ未測定**です。`comparison.csv`を実行後に確認してください。

注意：以前のAST統計量モデルと今回の生コードTF-IDF＋SVDモデルでは**表現次元・前処理・ハイパーパラメータが異なります**。したがって差をAST処理「のみ」に帰属させるのではなく、**特徴表現＋前処理＋モデル構成**の差として説明してください。また、元の実験とTest `sample_id` が本当に一致することを各実験の `predictions.csv` で検査してから、差を論じてください。

## 実装テスト

```powershell
python -m pytest -q tests/test_raw_cpp20000_regression.py
```

合成データのみのテストです。実際の20,000件のコードはこのパッチには同梱しておらず、実際のTest MAEをこちらでは生成していません。

## 参考資料

- scikit-learn `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn `TruncatedSVD`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- scikit-learn `Ridge`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
- scikit-learn `MLPRegressor`: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html
- scikit-learn `RandomForestRegressor`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
