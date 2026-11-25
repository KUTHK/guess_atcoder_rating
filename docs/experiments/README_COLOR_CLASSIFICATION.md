# AtCoder 8色・教師あり分類実験（skill_pipeline用）

## 目的と既存クラスタリングとの違い

このコードは **教師あり8クラス分類器を実際に学習・検証**します。以下のいずれでもありません。

- 既存の回帰モデルが推定したRatingを400刻みで区切る方法
- K-meansのクラスタ番号を事後的に8色へ当てはめる方法
- `python -m src.cluster_matrix` のような描画だけの処理

元コードから直接8色のクラスを推定します。モデルの学習に使う教師ラベルは、Train提出のAtCoder Ratingから作成した0〜7のクラス番号です。Validationのラベルはエポックごとの選択にのみ使用し、Testラベルは最終評価にのみ使用します。

| クラス | 色 | Rating |
|---|---|---|
| 0 | Gray（灰） | 0〜399 |
| 1 | Brown（茶） | 400〜799 |
| 2 | Green（緑） | 800〜1199 |
| 3 | Cyan（水） | 1200〜1599 |
| 4 | Blue（青） | 1600〜1999 |
| 5 | Yellow（黄） | 2000〜2399 |
| 6 | Orange（橙） | 2400〜2799 |
| 7 | Red（赤） | 2800以上 |

## 比較するモデル

| 実験名 | 学習器 | コード特徴 |
|---|---|---|
| majority | DummyClassifier（最多クラス） | なし。ベースライン |
| tfidf_logreg | LogisticRegression | TF-IDF → TruncatedSVD |
| ast_logreg | LogisticRegression | AST統計量 |
| ast_random_forest | RandomForestClassifier | AST統計量 |
| ast_mlp | MLPClassifier | AST統計量 |
| bert | BERTエンコーダ + 8次元分類ヘッド | 生コードのトークン列 |
| codebert | CodeBERTエンコーダ + 8次元分類ヘッド | 生コードのトークン列 |

BERTとCodeBERTには **CrossEntropyLoss** を使用します。回帰モデルの重み・出力は使用しません。事前学習済みの `google-bert/bert-base-uncased` / `microsoft/codebert-base` から8クラス分類としてファインチューニングを開始します。

- BERT/CodeBERT：固定25エポック。Early Stoppingなし。毎Epochチェックポイント保存。
- AST-MLP：固定25回の `partial_fit`。Early Stoppingなし。毎Epochチェックポイント保存。
- ダミー分類器・ロジスティック回帰・Random Forest：一括学習。エポックというパラメータはありません。

**ベストエポックを選ぶことと、Early Stoppingは別**です。全25エポックを完了した後、Validation Macro-F1が最良だった重みでTestを一度だけ評価します。Validationに現れない色はゼロ件であることをレポートに記録し、Macro-F1は8色すべての平均とします。

## 配置

この差分ZIPを **skill_pipeline のルート**に展開します。

```text
skill_pipeline/
  src/classify_colors.py
  src/models/color_classification/__init__.py
  src/models/color_classification/transformer.py
  configs/color_classification.yaml
  run_classify_check.bat
  run_classify_all.bat
  tests/test_color_classification.py
  README_COLOR_CLASSIFICATION.md
```

前提：既存のクラスタリングパッチ `src/cluster.py` と、50コンテストまたは100コンテストの半日実験の manifest/split/saved sample IDs が存在すること。依存関係は既存環境に加えて `pandas`, `matplotlib`, `numpy`, `scikit-learn`, `joblib`, `pyyaml`, `torch`, `transformers` を使います。

```powershell
python -m pip install numpy pandas matplotlib scikit-learn joblib pyyaml torch transformers
```

## 推奨実行（50コンテストのプレビューから再利用）

現在の `artifacts/latest_manifest.txt` と `latest_split.txt` が **abc100〜abc149の50コンテスト版**を指し、`artifacts/halfday/mixed_ast_<hash>.json` が保存済みなら、その**完全に同じTrain/Valid/Test**を使用できます。以前の100コンテストで完了したモデルを誤って参照しないように、`--latest-prepared` を指定します。

まず、色帯別サンプル数だけ確認します。学習は行いません。

```powershell
.\run_classify_check.bat
# 同等のPythonコマンド
python -m src.classify_colors --config configs/color_classification.yaml --latest-prepared --check-only
```

次に、軽量モデルで動作確認します。

```powershell
python -m src.classify_colors --latest-prepared --models majority tfidf_logreg ast_logreg ast_random_forest
```

全7モデルを一括実行（通常BERTとCodeBERTは **25 Epoch・Early Stoppingなし**）：

```powershell
.\run_classify_all.bat
# 同等のPythonコマンド
python -m src.classify_colors --config configs/color_classification.yaml --latest-prepared --models all
```

`run_classify_all.bat` は最新の準備済み50コンテスト（または現在選択中のmanifestに一致したデータ）を使います。**新しいmanifestやsplitを作り直す必要はありません。**

## 過去の完了済み実験を明示的に使用する

`--run-dir` で既存の回帰実験の `run_info.json` を利用できます。ただし、**回帰重みは一切使わず、サンプルIDだけ再利用**します。

```powershell
python -m src.classify_colors --run-dir "outputs/mixed_ast__codebert_raw/<実行ID>" --models all
```

まだ `src.halfday` の完了実験は存在しないが、manifestとサンプル一覧がある場合：

```powershell
python -m src.classify_colors --manifest "artifacts/manifest_abc100_abc149.jsonl" --selection "artifacts/halfday/mixed_ast_<hash>.json" --models all
```

`<実行ID>`、`<hash>` は実ファイル名に置き換えてください。ソース保存先を明示したい場合は `--data-dir "../scraping/AtCoderScraping/data"` を追加できます。

## 出力

```text
outputs/color_classification/<実行日時>/
  run_info.json                 # 使用サンプル・manifest SHA256・Seed・設定・色帯分布
  label_distribution.csv       # Train/Valid/Testの色別件数
  comparison.csv               # 全7モデルのAccuracy/Macro-F1/Weighted-F1など
  ast_feature_pipeline.joblib  # AST特徴抽出器（AST実験を実行した場合）
  tfidf_feature_pipeline.joblib
  bert/
    checkpoints/epoch_001.pt ... epoch_025.pt
    model_info.json            # Validationで選択したbest_epoch
    history.csv                # 各Epochの損失・Accuracy・Macro-F1
    learning_curves.png        # Train/Valid Loss, Accuracy, Validation Macro-F1
    confusion_matrix.png       # 真の色×予測色：件数/行正規化%（混同行列）
    confusion_matrix.csv
    confusion_matrix_row_pct.csv
    classification_report.json # 各色Precision/Recall/F1/Support
    predictions.csv            # 個別予測結果
    metrics.json
  codebert/
  ast_mlp/
  ast_random_forest/
  ast_logreg/
  tfidf_logreg/
  majority/
```

軽量モデルは学習エポック曲線を生成しません。**Confusion Matrixは全モデルで保存**します。

## 評価

主指標は **Macro-F1** と **Accuracy** です。赤・橙・黄の提出が少ない場合、Accuracyだけでは不十分なので、各色のRecall・F1・件数を一緒に確認します。

- `macro_f1`：0〜7の8色すべてを含むマクロ平均。存在しない色のF1も0として計算します。
- `weighted_f1`：サンプル数で加重した平均。少数色の誤分類が目立ちにくくなります。
- `macro_recall_8`：8色すべてのRecall平均。
- `confusion_matrix.png`：行＝実際のRating色帯、列＝モデルが直接予測した色帯。K-meansのクラスタ番号ではありません。

モデルにより同じTrain/Valid/Testサンプルが使われるよう、保存済みサンプルIDの重複とユーザ分割の交差をチェックします。**Testはベストエポック選択やハイパーパラメータ調整に使いません。**

## GPU・保存容量

RTX 2070（VRAM 8GB）で `batch_size: 8`・`max_length: 256` を初期設定にしました。CUDAメモリ不足なら `configs/color_classification.yaml` の `transformer.batch_size` を4に変更してください。`fp16: true` にするとAMPを使いますが、実機での動作確認が必要です。

各EpochのBERT/CodeBERT重みを保存するため、25Epoch×2モデルは**数十GB程度の空き容量**を要する可能性があります。以前の回帰実験のチェックポイントを上書きしません。

## テスト

```powershell
python -m pytest -q tests/test_color_classification.py
```

この環境では軽量分類器・AST-MLP・2Epochの模擬Transformerモデルを実行してテストしました。**実際のHugging Face事前学習重みとWindows/CUDAを使用した25Epochの本番学習は未実施**です。

## 参考資料

- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
- https://huggingface.co/docs/transformers/training
