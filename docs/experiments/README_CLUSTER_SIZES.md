# C++データ数比較：6,000／12,000／20,000件でクラスタリング

既存の `skill_pipeline` に **新規ファイルだけ**を追加するパッチです。以前の回帰・8色分類・クラスタリングの成果物は変更しません。

## 何をするか

C++提出コードのデータ数比較実験（例：`study_cpp_n6000_L256__codebert_raw`）の `run_info.json` と、学習時に固定した `sample_ids_file` を再利用します。

| 条件 | Train | Validation | Test |
|---|---:|---:|---:|
| n6000 | 6,000 | 800 | 800 |
| n12000 | 12,000 | 800 | 800 |
| n20000 | 20,000 | 800 | 800 |

- Validation/Testの**提出ID集合が完全一致**すること、各条件でユーザがTrain/Valid/Testをまたがないことを事前検査します。異なる場合は開始しません。
- TrainのIDが6,000⊆12,000⊆20,000になっているかを検査し、入れ子でない場合は警告します。
- 入力特徴は `tfidf` / `ast` / 事前学習済み `bert` / 事前学習済み `codebert` の4種類です。
- K-means（MiniBatchKMeans）のクラスタ数を `k=4,8,12` で実験します。Trainのコード**特徴量**だけでクラスタを学習します。Ratingは学習に使用しません。
- TF-IDF+SVDとAST正規化は**Trainサイズごとにfit**します。これによりデータ数の違いを比較できます。
- BERTとCodeBERTはファインチューニングを行わず、事前学習済みモデルを使って特徴ベクトルを抽出します。同じ提出を繰り返しエンコードしないよう、**3条件の提出IDの和集合について一度ずつ**特徴を計算し、各条件で共有します。
- 既存 `src.cluster_matrix` と同様、各kで色帯×クラスタのヒートマップを保存します。k=8では、Trainラベルだけでクラスタを色帯に対応付けた補助的な混同行列も保存します。

> **教師あり8色分類とは異なります。** 8色予測器の学習をするプログラムではなく、Ratingを使わないK-meansを各サイズで学習し、後からRatingとの一致度を調べるプログラムです。

## インストール

1. `skill_pipeline` のルートに今回の差分ZIPを展開します。
2. 以下の既存ファイルがあることを確認してください（以前のクラスタリングパッチ由来）。

```
src/cluster.py
src/cluster_matrix.py
configs/clustering.yaml
```

3. 必要なら `python -m pip install numpy pandas matplotlib scikit-learn scipy pyyaml joblib` を実行します。BERT/CodeBERTは既存環境のPyTorchとTransformersを利用します。

## 実行手順

PowerShellでプロジェクトルートから実行します。

### 1. データの整合性を確認（最初に実行）

```powershell
.\run_cluster_sizes_check.bat
```

次のような表示が出れば、学習済みのC++比較実験を正しく見つけています。

```
VERIFIED: fixed Validation/Test (800 each), user-independent splits, nested_train=True
STUDY REFERENCES:
  n=6000: ...\outputs\study_cpp_n6000_L256__codebert_raw\... | dataset_id=...
  n=12000: ...\outputs\study_cpp_n12000_L256__codebert_raw\... | dataset_id=...
  n=20000: ...\outputs\study_cpp_n20000_L256__codebert_raw\... | dataset_id=...
DRY RUN: no raw source files read; no models fitted; no outputs written.
```

`dry-run`ではコード読み込みもクラスタ学習も行いません。

### 2. 軽量モデルで3条件を実行

```powershell
.\run_cluster_sizes_light.bat
```

TF-IDFとASTそれぞれについて、3サイズ×3クラスタ数を評価します。

### 3. BERT・CodeBERTも含む全モデルを実行

```powershell
.\run_cluster_sizes_all.bat
```

デフォルトでは実行ごとに新しい出力ディレクトリを作ります。同じ出力ディレクトリで続きから実行したい場合：

```powershell
.\run_cluster_sizes_light.bat --output-dir .\outputs\clustering_sizes\cpp_L256_comparison
.\run_cluster_sizes_all.bat   --output-dir .\outputs\clustering_sizes\cpp_L256_comparison
```

すでに正常完了したモデルとサイズの結果は再利用します。同じ出力先への異なるデータセットの混入を検出した場合は停止します。途中失敗したモデルフォルダが残っている場合はエラーで止まるので、そのフォルダだけ確認して対処してください。

### Pythonから直接実行

```powershell
python -m src.cluster_sizes --dry-run
python -m src.cluster_sizes --models tfidf ast
python -m src.cluster_sizes --models all
```

ユーザ単位で1ユーザの複数提出を平均してクラスタリングする場合：

```powershell
python -m src.cluster_sizes --models tfidf ast --unit user
```

### 参照先を見つけられない場合

デフォルトでは `outputs/study_cpp_n6000_L256__*/<run>/run_info.json` のような **完了済み実験**を自動検索します。`run_info.json`には `manifest`、`sample_ids_file` が必要です。別の名前で保存している場合、明示的に指定できます。

```powershell
python -m src.cluster_sizes --dry-run `
  --run-dir-6000  '.\outputs\study_cpp_n6000_L256__codebert_raw\<実行日時>' `
  --run-dir-12000 '.\outputs\study_cpp_n12000_L256__codebert_raw\<実行日時>' `
  --run-dir-20000 '.\outputs\study_cpp_n20000_L256__codebert_raw\<実行日時>'
```

`<実行日時>`は実際のフォルダ名に置き換えてください。Windowsで参照先を探すには：

```powershell
Get-ChildItem .\outputs -Recurse -Filter run_info.json |
  Where-Object { $_.FullName -match 'study_cpp_n(6000|12000|20000)_L256' } |
  Select-Object FullName
```

元データの場所が異なる場合：

```powershell
python -m src.cluster_sizes --models all --data-dir '..\scraping\AtCoderScraping\data'
```

**注意：** まだデータセットを準備しただけで学習結果の `run_info.json` が存在しない場合、この版では自動発見できません。その場合は、対応する提出ID一覧を読み込むための追加対応が必要です。データの再抽出や再スクレイピングを勝手に開始しません。

## 出力

```
outputs/clustering_sizes/<実行日時>/
  run_info.json                    # 3条件の出典、各dataset_idとIDハッシュ
  comparison.csv                   # 3サイズ×特徴表現×kを一括比較
  test_ari_rating_color_k8.png    # 3サイズでARIを比較
  test_ami_rating_color_k8.png    # AMI
  test_cluster_median_mae_k8.png  # TrainのRating中央値で後処理した補助MAE
  train_silhouette_k8.png          # Silhouette
  _shared_embeddings/             # BERT/CodeBERT共通ベクトル（再利用可能）
  n6000/
    tfidf/
      metrics.csv
      assignments.csv
      clusters_k8.png
      rating_by_cluster_k8.png
      confusion_matrix_k8.png
      aligned_confusion_matrix_k8.png
      ... k=4,12のグラフ
    ast/
    bert/
    codebert/
  n12000/
    tfidf/ ...
  n20000/
    tfidf/ ...
```

## 比較するときの注意

- **主指標は Test ARI・AMI**：AtCoder色帯とクラスタ割り当ての一致度（ラベルの番号入れ替えに不変）。K-means学習にはRatingを使用しません。
- **Train Silhouette**：クラスタのまとまり具合を表す指標であり、Ratingとの関係を保証するものではありません。
- **補助MAE**：Trainのクラスタ別Rating中央値を使うため、純粋な教師なし指標ではありません。回帰モデルのTest MAEと比較するときは、この違いを明示してください。
- **k=8のaligned混同行列**：Train Ratingを使って色名を割り当てた後の結果であり、教師あり8色分類器の混同行列ではありません。
- 3条件のTest提出は同一でも、Trainの規模を変更するとTF-IDF/SVDの特徴空間やK-means中心は変化します。違いはK-meansの再学習を含む効果です。
- `comparison.csv` の結果で、kをTest ARI/AMI最大になるよう事後選択すると過大評価につながります。kをTrain Silhouetteなどで選ぶか、kごとに条件を固定して比較してください。
- 元データパスや選択IDを変えた再実行では、以前の出力フォルダとは別の `--output-dir` を使ってください。

## テスト

```powershell
python -m pytest -q tests/test_cluster_sizes.py
```

## 参考文献

- scikit-learn：K-means — https://scikit-learn.org/stable/modules/clustering.html#k-means
- scikit-learn：Adjusted Rand Index — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
- scikit-learn：Adjusted Mutual Information — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_mutual_info_score.html
