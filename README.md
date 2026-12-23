# AtCoder プログラマ能力推定

AtCoder の提出コードから Rating を推定し、入力表現・モデル・損失関数による違いを比較します。回帰、灰色かどうかの二値分類、8色分類、クラスタリングに対応しています。

## 最初に確認すること

リポジトリのルートで実行します。Python 3.12 でテストしています。

```sh
python -m pip install -r requirements.txt
python -m src datasets
python -m src cluster-sizes --dry-run
```

`datasets` は保存済みの提出IDと Rating を照合し、現在の manifest・ユーザー分割に対応するデータセットを表示します。ここまでは提出コード本体や学習済みモデルがなくても確認できます。

AST を使う場合は `requirements-ast.txt`、BERT 系の実験と全テストには `requirements-codebert.txt` を使います。後者には基本・AST の依存関係も含まれます。

```sh
python -m pip install -r requirements-codebert.txt pytest
python -m pytest -q
```

## 実験する

提出コードとメタデータは別途必要です。使用する YAML の `data_dir` を、`abc100/<ユーザー>/<提出ID>.txt` などがあるディレクトリに合わせてください。相対パスの基準はリポジトリのルートです。

```sh
python -m src language-size --languages cpp --sizes 6000 --models codebert_raw --dry-run
python -m src language-size --languages cpp --sizes 6000 --models codebert_raw --loss huber --delta 1.0 --skip-profile
python -m src compare
```

同じ条件で `--loss mse` や `--loss mae` に切り替えるときは `--delta` を外します。学習結果は毎回別のフォルダに保存します。言語・件数別実験と short512 は同じ条件の完了済み結果を再利用します。再学習には `--force-retrain` を指定します。

| 目的 | コマンド |
| --- | --- |
| コマンド一覧を確認 | `python -m src --help` |
| 新しいデータの一覧と分割を作成 | `python -m src manifest` の後に `python -m src split` |
| 単一の回帰実験 | `python -m src train --experiment linear_tfidf` |
| 二値分類の事前確認 | `python -m src binary --check-only` |
| 8色分類の事前確認 | `python -m src classify --latest-prepared --check-only` |
| 実験一覧を再構築 | `python -m src index` |

## 結果を探す

新しい実験の標準保存先は `outputs/<データセット>/<タスク>/<入力表現>/<モデル>/<損失関数>/<実行ID>/` です。まず `outputs/index.csv` の `run_dir` を確認してください。比較表は `outputs/comparisons/` に保存します。

既存の `outputs/` は一括移動しません。過去のコマンドや Windows 用の `scripts/*.bat` も引き続き使えます。提出コード・過去の学習結果・重みは Git の管理対象外です。

- [出力規則・損失関数・比較と再開の方法](docs/EXPERIMENT_LAYOUT.md)
- [実験ごとのドキュメント](docs/INDEX.md)
- [旧実装の取り扱い](legacy/README.md)
