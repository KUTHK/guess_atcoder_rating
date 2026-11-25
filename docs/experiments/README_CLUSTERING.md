# クラスタリング比較実験（AtCoder / 既存のskill_pipeline用）

## 目的

既存の半日比較実験と**完全に同じ提出IDのTrain/Validation/Test**を使い、RatingをK-meansに与えずコード特徴からクラスタリングする。各クラスタのRating分布、AtCoder色帯（Rating // 400）との一致度を**後から**確認する。

次の4表現を比較する：

- `tfidf`：コードからTF-IDFを抽出、TrainのみでTruncatedSVD(64)を学習
- `ast`：既存の `src.common.ast.statistics` によるAST構文統計
- `bert`：`google-bert/bert-base-uncased` 事前学習済みエンコーダー、masked mean pooling
- `codebert`：`microsoft/codebert-base` 事前学習済みエンコーダー、masked mean pooling

**注意**：このBERT/CodeBERTは以前の25エポックでRating回帰にファインチューニングした重みではなく、事前学習済みモデルです。レーティングを学習していない表現の比較を主目的にしています。PyTorch/CUDAが使える場合GPUで埋め込みを抽出し、そうでなければCPUで処理します。

同じ **k=4, 8, 12** に対してMiniBatchKMeansでクラスタ中心を学習します。

## 使用するデータ

`configs/clustering.yaml` の `reference_experiment` は既定で `mixed_ast__codebert_raw`。その最新の完了済み実験 `run_info.json` の `sample_ids_file` と `manifest` を再利用します。

この方式は現在の `artifacts/latest_manifest.txt` のポインタを参照しません。50コンテスト実験と100コンテスト実験が共存していても**モデル学習時に確定した提出を再利用**します。

- Train（例：6000件）：特徴変換・K-meansの学習のみ
- Validation（例：800件）：参考評価
- Test（例：800件）：最終比較

いずれもRatingをK-meansに使いません。同じユーザの提出がTrainとTestにまたがらない、元のユーザ単位の分割を引き継ぎます。

## インストール

差分ZIPをskill_pipelineのルートに展開した後、PowerShellで：

```powershell
python -m pip install numpy pandas matplotlib scikit-learn scipy pyyaml joblib
```

BERTとCodeBERTを実行する場合は、さらに `torch transformers` が必要です（すでに既存の学習環境にあるなら再導入不要）。

## 実行

### 1. 軽量モデルで動作確認（推奨）

```powershell
python -m src.cluster --config configs/clustering.yaml --models tfidf ast
```

より短時間の動作確認（Trainの先頭1000件を使用。これは比較用の本番実験ではありません）：

```powershell
python -m src.cluster --config configs/clustering.yaml --models tfidf --max-train 1000
```

### 2. 全モデルでクラスタリング

```powershell
.\run_cluster_all.bat
```

等価なコマンド：

```powershell
python -m src.cluster --config configs/clustering.yaml --models all
```

### 3. ユーザ単位でもクラスタリング

```powershell
.\run_cluster_users.bat
```

各ユーザのコードベクトルを平均してクラスタリングします。評価時のユーザRatingは、選択された提出に付いているRatingの中央値を使用します。全ての変換器はTrainの提出だけでfitします。データ数はユーザ数になります。

### 4. 特定の学習実験・提出を使う

```powershell
python -m src.cluster --config configs/clustering.yaml --models tfidf ast --run-dir 'outputs/mixed_ast__codebert_raw/20261114_011829_344803'
```

これは過去の100コンテスト版の例です。50コンテスト版が完成している場合は、50コンテスト版のモデル実験の`run_dir`を指定してください。

元データが見つからない場合には次のように明示指定できます。

```powershell
python -m src.cluster --models tfidf ast --data-dir '../scraping/AtCoderScraping/data'
```

## 出力ファイル

毎回、新しい日時付きフォルダを作成します（既存出力は上書きしません）。

```text
outputs/clustering/<実行日時>/
  run_info.json
  comparison.csv                   # モデル×kの結果一覧
  tfidf/
    metrics.csv                    # Silhouette / ARI / AMI / cluster_median_mae
    assignments.csv                # 全提出・クラスタ割り当て
    cluster_rating_k8.csv          # 各クラスタのRatingの平均・中央値・標準偏差・言語・問題
    clusters_k8.png                # PCA投影、クラスタとRatingで色分けした散布図
    rating_by_cluster_k8.png       # クラスタごとのRating箱ひげ図
    feature_pipeline.joblib
    kmeans_k8.joblib
    ... (k=4,12も同様)
  ast/
  bert/
  codebert/
```

## 評価の読み方

- `train_silhouette` は特徴空間の分離の良さ（高いほどまとまりが良い）を示します。ただしRatingの分離を意味しません。
- `test_ari_rating_color`、`test_ami_rating_color` が高ければ、AtCoder色帯との一致が良いことを示します。偶然に近い場合、ARIは0前後です。
- `test_cluster_median_mae` は**TrainのRating中央値で各クラスタを後から校正した**場合の回帰MAEです。これは純粋な教師なし評価ではなく、TrainのRatingを用いた補助的な評価指標です。`test_train_median_baseline_mae`（Train全体のRating中央値のみを予測）とも比較してください。
- `dominant_language`、`dominant_problem` を確認してください。クラスタが言語・問題の違いで分かれているだけの可能性があります。
- 試すkの選択はTrainのSilhouette等で行い、TestのARI/AMIを見て有利なkを後から選ばないでください。

## 処理時間の注意

`tfidf` と `ast` は比較的軽量ですが、AST解析器が利用可能である必要があります。BERT・CodeBERTの埋め込み抽出では、初回モデルダウンロードと数千件の推論時間がかかります。こちらはファインチューニングをしないため、25エポックの再学習は必要ありません。

## テスト

```powershell
python -m pytest -q tests/test_cluster.py
```

## 参考文献

- scikit-learn: [Clustering text documents using k-means](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)
- scikit-learn: [Clustering metrics](https://scikit-learn.org/stable/modules/clustering.html)

## 混同行列・色帯×クラスタ行列を描画する（追加機能）

**クラスタリングを再実行する必要はありません。** 既存の `assignments.csv` があれば、そのファイルからグラフを作成できます。プロジェクト直下で：

```powershell
python -m src.cluster_matrix
# または
.\run_cluster_matrices.bat
```

最新の結果ではなく、特定の実行を指定する場合：

```powershell
python -m src.cluster_matrix --run-dir "outputs/clustering/<実行日時>"
# ASTの8クラスタだけ
python -m src.cluster_matrix --run-dir "outputs/clustering/<実行日時>" --models ast --k 8
```

今後の `python -m src.cluster --models all` の実行では、自動的にこれらの図も保存します。

### 保存されるグラフ

モデル別の `outputs/clustering/<実行日時>/<モデル>/` に保存します。

```text
confusion_matrix_k4.png                # 実色帯（行）×クラスタ番号（列）、件数と行割合
confusion_matrix_k8.png                # 同上
confusion_matrix_k12.png               # 同上
cluster_color_counts_k8.csv            # 件数表
cluster_color_row_percent_k8.csv       # 色帯ごとに合計100%の割合表
aligned_confusion_matrix_k8.png        # Trainでクラスタ番号→色帯を対応付けた8×8混同行列
aligned_confusion_matrix_k8.csv        # 同じ8×8の件数
cluster_to_color_k8.csv                # クラスタ番号と対応付けた色帯
aligned_confusion_matrix_k8_info.json  # 対応付け方法とTest正解率
```

**注意**：K-meansのクラスタ番号自体に色帯の意味はありません。したがって、`confusion_matrix_k4.png` / `k8.png` / `k12.png` は厳密には「混同行列」ではなく**色帯とクラスタのクロス集計表**です。色帯は縦軸、クラスタIDは横軸です。各図には件数と色帯（行）ごとの割合を並べて表示します。

8クラスタについてだけ、**TrainのRating色帯とクラスタの件数を使い、ハンガリアン法で1対1に対応付けた後、Testで評価した混同行列**を `aligned_confusion_matrix_k8.png` に保存します。この対応付けは教師ラベルを使う**事後処理**であり、K-means自体がRatingを学習するわけではありません。ARl・AMI・Silhouetteとは区別して解釈してください。

混同行列にはTestデータだけを使用し、Testの正解ラベルを対応付けの学習に使いません。元の `assignments.csv`・manifest・学習結果は変更しません（同じ実行フォルダへ再作成するグラフファイルのみ更新されます）。
