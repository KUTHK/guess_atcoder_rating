# 100コンテスト・混合言語・固定エポック比較実験

目的：AtCoder 100コンテストの混合言語データから、CodeBERT、通常のBERT、TF-IDF + Ridge、AST統計量 + Ridge / Random Forest / MLP、平均値ベースラインを、**完全に同じTrain / Validation / Testの提出コード**で比較する。

## 一括実行（Windows / PowerShell）

初回のみ、プロジェクトルートで依存関係をインストールします。

```powershell
python -m pip install -r requirements.txt -r requirements-codebert.txt
```

以下のコマンドを実行します。`.venv` があればそのPythonを使用します。

```powershell
.\run_all_25ep.bat
```

バッチは順に実施します。

1. `python -m src.prepare_100 --config configs/halfday.yaml` — 有効な100コンテストmanifestとsplitがある場合は**再利用**。なければ、新しいファイル名で生成し旧データを保持。
2. `python -m src.halfday --config configs/halfday.yaml` — 全7モデルを順番に学習・評価。各実験は日時付きの新規出力先に保存。

バッチを使用しない場合も上の2つのPythonコマンドを順番に実行すれば同じです。

### 対象となる100コンテスト

すでに **100コンテスト分のmanifestとそれに整合するsplit** がある場合はそれらを再利用します。それ以外の場合は、`data/` に存在する `abc数字` 形式のコンテスト（`metadata.json` があるもの）から**番号の小さい順に100件**を自動選択します。

特定の100コンテストを指定する場合は `configs/contests_100.txt` を作り、**1行につき1つのコンテストID（重複なし、100行）**を書いてください。ファイルがある場合、バッチはそれを優先します。選んだ100コンテストは `artifacts/contests_100*.txt` に保存されます。

> `--contest-file` を指定した場合は、その集合と一致しない既存manifestは再利用しません。manifest自体は絶対に上書きしません。

### 事前確認だけ行う

100コンテストmanifestとsplitを準備してから、次のコマンドを実行します。

```powershell
.\preview_25ep.bat
# または
python -m src.halfday --config configs/halfday.yaml --dry-run
```

サンプル数、選択されたエポック数、予測時間を表示します。モデルは学習しません。抽出した提出IDは `artifacts/halfday/` に保存されるため、同じデータを使用した再実験が可能です。

## 実験条件（`configs/halfday.yaml`）

| 設定 | 既定値 |
|---|---|
| 対象コンテスト | 100（事前に準備） |
| 言語条件 | **混合言語1条件**。AST解析器が使用可能な言語のみ |
| Train / Valid / Test | 上限 6,000 / 800 / 800 |
| Seed | 42 |
| BERT / CodeBERT | Batch 8、最大256トークン |
| 目標・最低エポック数 | 25 / 10 |
| Early Stopping | **無効**。学習中の時間制限による停止も**無効** |
| 全体の想定予算 | 12時間（あくまで見積もり） |

100コンテストから抽出した **同じ `mixed_ast` サンプル集合** をすべてのモデルに渡します。ASTに対応していない言語は全モデル共通で抽出時に外します。これによりモデル間の評価対象のずれを防ぎます。

### エポック数の決め方

学習を開始する前に、`schedule.min_epochs`（10）〜`schedule.target_epochs`（25）の範囲で、**BERT/CodeBERT共通のエポック数**を一度だけ選択します。通常は25エポックが選ばれます。見積もりが12時間に収まらない場合には、開始前に10〜24エポックに調整します。10エポックすら予算に収まらないと推定された場合は**学習開始前にエラー**にします。

学習が開始された後は、Validation指標が悪化しても、予定したエポック数を最後まで実行します。時間切れによるEpoch境界での自動停止も行いません。**その代わり12時間以内の完了を保証するものではありません。**

`training.bert.batch_size` / `training.codebert.batch_size`、`datasets.mixed_ast.caps` を調整できます。Batch Sizeを変えると、実測の0.486秒/バッチをそのまま使った時間見積もりは不正確になるため、実測し直すのが安全です。VRAM不足時はBatch Sizeを4へ減らしてください。

### 時間見積もりの根拠

提供された計測ログ：2,608 batchを21分07秒（約0.486秒/batch）、Batch Size 8、RTX 2070。Train上限6,000件を25エポック学習すると1モデルあたり18,750 batchです。単純比例で約2.53時間/モデル、BERTとCodeBERTで約5.06時間の学習部分となります。

実行計画は上記に**速度変動係数1.6**、Validationとモデル初期化の時間、他モデル・AST処理用90分、予備40分を加算し、6,000件・25エポックの見積もりは**約11.06時間**です。これは実測値に基づく計画用の計算であり、100コンテスト全体・通常BERT・AST解析の速度を計測したものではありません。

### モデルごとのエポックの意味

- **BERT / CodeBERT**：各25エポックを実行し、各エポックのチェックポイントと学習曲線を保存。ベストモデルはValidation MAEによって選択（Early Stoppingとは異なる）。
- **AST MLP**：同じ回数（通常25）の反復学習。Early Stoppingは無効、各反復のチェックポイントと学習履歴を保存。
- **Ridge / Random Forest / 平均値ベースライン**：通常の `fit` 方式であり、エポック数の設定はありません。

**AST統計量を使うMLP/Ridge/Random ForestはASTグラフを直接入力するモデルではありません。** AST-GNNや本来のデータフロー入力を持つGraphCodeBERTは、この版には含まれていません。

## 保存先

```text
artifacts/
  manifest_100*.jsonl              # 既存ファイルは上書きしない
  splits/manifest_100*_seed42*.json
  contests_100*.txt                # 採用コンテスト一覧
  halfday/mixed_ast_<hash>.json    # 全モデル共通の固定サンプルID
outputs/
  mixed_ast__codebert_raw/<実行ID>/
    checkpoints/epoch_001.pt ... epoch_025.pt
    best/best_epoch.txt
    history.csv
    learning_curves.png
    rating_scatter.png
    predictions.csv
    metrics.json
    run_info.json
    config_snapshot.yaml
  mixed_ast__bert_raw/<実行ID>/...
  mixed_ast__ast_mlp/<実行ID>/...
  mixed_ast__ast_random_forest/<実行ID>/...
  halfday_comparison*.csv          # 全モデル比較表
```

学習済みモデル・manifest・splitの保存先は上書きされません。実験途中で失敗した場合も、完了済み実験とその学習履歴を残して、バッチはエラー終了します。エラー解決後に再実行すると、**既存の完了結果をスキップせず、全実験を新しい実行IDで再実行**します（自動学習再開機能ではありません）。

## 注意点

- `mixed_ast` なので、AST非対応言語の提出は**BERTも含め全モデルの比較から除外**されます。全言語でBERTのみ実験する場合は、別の実験データセットとして実施してください。
- 同じ投稿者がTrainとTestにまたがらないよう、事前のユーザ単位splitを使用しています。
- 100コンテストを入力元にしますが、6,000件の一様抽出により、個々のコンテストから採用する件数は均等ではありません。`run_info.json`の対象コンテスト一覧は母集団を示します。
- BERT系は各Epochの重みを保存します。25Epoch×2モデルで**数十GB**のディスク容量が必要になり得ます。
- 初回はHugging Faceモデルのダウンロードが必要な場合があります。進捗表示は `tqdm` です。
