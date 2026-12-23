# 実験の保存・比較ルール

## データセットから結果を探す

例として、C++ 20,000 件を使った実験は次の場所に保存されます。末尾の `<run_id>` は UTC の実行日時とランダムな識別子です。

| 実験 | 新しい実行の標準保存先 |
| --- | --- |
| CodeBERT で Rating を回帰 | `outputs/study_cpp_n20000_62b326191739/regression/raw/codebert/huber/<run_id>/` |
| BERT に AST ノード列を入力して二値分類 | `outputs/study_cpp_n20000_62b326191739/classification_binary/ast_tokens/bert/focal/<run_id>/` |
| TF-IDF と SVD による8色分類 | `outputs/study_cpp_n20000_62b326191739/classification_8color/tfidf_svd/random_forest/native/<run_id>/` |
| AST 統計量でクラスタリング | `outputs/study_cpp_n20000_62b326191739/clustering/ast_statistics/kmeans/native/<run_id>/` |

データセット名の末尾は ID の先頭12桁です。照合には `metadata.json` の完全な `dataset_id` を使います。共通回帰では manifest、ユーザー分割、各分割の提出IDと Rating から SHA-256 を計算します。提出コード本文の変更は検出しません。手動指定や古い選択情報は、確認できる入力に限って識別子を作ります。

`L256` と `L512` はトークン長なので同じ提出集合なら同じフォルダに入ります。`short512` は4通りの表現・トークナイザーで長さを検査して提出集合を絞るため、通常版とは分けます。現在の分割と一致する選択は `python -m src datasets` で確認できます。

## ファイルと比較表

| 場所 | 内容 |
| --- | --- |
| 各実行の `config.yaml` | モデル別の設定や上書きした値、損失関数のパラメータ |
| 各実行の `metadata.json` | データセットID、分割ごとのハッシュ、実行条件、状態、所要時間、取得できた場合の Git コミット |
| `metrics.json` と `predictions.csv` | 回帰・分類の評価値とテスト予測 |
| `metrics.csv` と `assignments.csv` | クラスタ数ごとの評価値と割当結果 |
| `history.csv`・図・モデル・チェックポイント | 対応する学習器が生成。従来のファイル名を維持 |
| `outputs/index.csv` | 実行終了時に更新する一覧。手動での再構築は `python -m src index --outputs outputs` |
| `outputs/comparisons/<実験名>/<実行ID>/` | 比較表、共有特徴量、複数モデルをまとめた実験の参照情報 |

`run_info.json` と `config_snapshot.yaml` は既存ツール用の互換ファイルです。複数モデルの結果を参照する `runs.json` 内のパスは `outputs/` からの相対パスです。移動や ZIP 化では `outputs/` 全体を含めます。学習に使った元データへの絶対パスは、別のPCでの再予測時に確認してください。

`python -m src compare` は完了した回帰実験をデータセットごとに並べて新規の比較表を作ります。モデル同士の比較ではタスク、データセットID、前処理、seed を揃えます。学習件数の違いを調べる場合は `valid_fingerprint` と `test_fingerprint` を照合します。分類の `test_accuracy` は比率、共通回帰の `test_color_accuracy` は百分率です。

## 学習損失とモデル選択

| 対象 | 損失関数 | チェックポイント選択 |
| --- | --- | --- |
| BERT・CodeBERT 回帰 | `mse`（既定）、`mae`、`huber` | 検証 MAE が最小 |
| BERT・CodeBERT 二値・8色分類 | `cross_entropy`（既定）、`focal` | 検証 Macro F1 が最大。同点なら検証損失が小さい方 |
| C++ 20,000 件の専用 RMAE 実験 | `rmae` 固定 | 検証 RMAE が最小 |
| 古典的モデル・クラスタリング | モデル固有の `native`、回帰 MLP は `mse` | 学習器に依存 |

回帰の BERT 系は学習データの平均と標準偏差で Rating を標準化します。Huber の `delta` は標準化した単位で、既定値は 1.0 です。検証 MAE とテスト MAE は元の Rating 単位です。テスト結果を使って学習条件やエポックを選ばないようにします。

単一の回帰実験は `configs/training.yaml` のモデル直下に指定します。

```yaml
codebert:
  loss: {name: huber, delta: 1.0}
```

`configs/experiments.yaml` の各実験の `training.loss` で上書きできます。既存の実験名で1回だけ変えるには CLI から指定します。

```sh
python -m src train --experiment codebert_raw --loss huber --delta 1.0
```

`halfday.yaml`、`language_size_study.yaml`、`short512_study.yaml` では `training.codebert.loss` や `training.bert.loss` に指定します。`language-size` は CLI で両方の Transformer に同じ損失を指定できます。データ、前処理、モデル、学習条件、損失が一致した完了済み実験だけを再利用します。

分類は `configs/binary_rating.yaml` または `configs/color_classification.yaml` の次の箇所を編集します。

```yaml
transformer:
  loss: {name: focal, gamma: 2.0}
```

`gamma` は0以上、既定値は2です。重み付けは `class_weights` で独立に指定します。Focal Loss は各サンプルの損失に重みを掛けて算術平均します。重み付き交差エントロピーは重みの和で割ります。学習損失の値には尺度の違いがあるため、評価には共通の検証指標を使います。

## 以前の実験との互換性

- 旧形式の回帰結果は読み取り対象に含めます。個別のメタデータがない旧形式の分類・クラスタリングは一覧に含まれない場合があります。
- 対応コマンドで `--output-dir` に独自の保存先を指定した場合は従来の配置を使います。再開時は元の比較フォルダを指定します。二値分類の追加学習は `--continue-from` と `--additional-epochs` を使います。
- 言語・件数別実験と short512 は新規学習の完了後に既定で最良の重みを残します。全エポックを残すには `--keep-all-checkpoints` を付けます。再利用する過去の実験は整理対象外です。
- C++ の raw と AST の比較図は `python -m tools.plots.plot_cpp_regression_raw_vs_ast --loss mse` で作成します。損失を指定しなければ既定は MSE です。Huber の `delta`、seed、その他の条件は一覧でも確認してください。
- 提出の選択情報とユーザー分割は `artifacts/` にあります。各実験で再分割せず、対応する manifest と合わせて保持してください。
