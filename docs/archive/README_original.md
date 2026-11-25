# Programming-skill estimation — 比較実験パイプライン

AtCoderの提出コードからRatingを予測し、**前処理・入力表現・モデルの違い**を比較するPython実装です。既存のCodeBERT研究のデータ構造に合わせた実験基盤として作成しています。

## 構成

```text
src/
  common/                圧縮manifest・ユーザ分割・Dataset・AST・評価・可視化
  models/
    mean/                平均Rating予測ベースライン
    linear/              Ridge回帰
    random_forest/       Random Forest
    codebert/            CodeBERT + 回帰ヘッド、エポック別保存
  run.py                 CLI: manifest / split / train / predict / plot / compare
configs/
  experiments.yaml       データパス、対象コンテスト、比較する実験の定義
  training.yaml          Seed、Epoch、Batch size、学習率など
artifacts/                manifest・分割定義（生成物。古い版も保存）
outputs/                  実験別のモデル、履歴、グラフ（生成物）
```

## セットアップと実行（Windows PowerShell）

```powershell
python -m pip install -r requirements.txt
# ASTを使う場合:
python -m pip install -r requirements-ast.txt
# CodeBERTを使う場合:
python -m pip install -r requirements-codebert.txt

# configs/experiments.yaml の data_dir を実データに合わせる
python -m src.run manifest --contests abc100 abc101
python -m src.run split
python -m src.run train --experiment mean_baseline
python -m src.run train --experiment linear_tfidf
python -m src.run train --experiment codebert_raw
python -m src.run compare
```

`--contests` を省略した場合は`configs/experiments.yaml`の`contests`を使い、`contests: []`なら全コンテストを対象にします。`python -m src.run train`で設定にある実験を順番に実行します。**AST実験には追加ライブラリが必要**で、CodeBERTの初回実行には事前学習モデルの取得が必要です。CPUでのCodeBERT学習には時間がかかります。

## 1. manifestを上書きしない

`manifest.py`はコンテストごとに1行の圧縮JSONLを書き出します。最初の行が構造情報です。提出コード本文は保存しません。

```text
artifacts/
  manifest.jsonl          # 初回
  manifest_002.jsonl      # 2回目
  manifest_003.jsonl      # 3回目
  latest_manifest.txt     # 最後に生成したmanifestへの参照
  splits/
    manifest_seed42.json
    manifest_002_seed42.json
  latest_split.txt
```

**既存manifestは絶対に上書きしません**。同じコマンドを再実行すると別名で保存されます。`split`は直近のmanifestを使用し、`train`は分割結果に紐付いた**元のmanifest**を使用します。異なるmanifestを指定した場合はSHA-256を照合してエラーにします。

特定ファイルを指定して分割・学習したい場合：

```powershell
python -m src.run split --manifest artifacts/manifest.jsonl
python -m src.run train --split-file artifacts/splits/manifest_seed42.json --experiment codebert_raw
```

### 入力データ

```text
data/
  abc100/
    metadata.json                   # {"results": [{"UserScreenName":..., "Rating":..., "IsRated":...}]}
    some_user/
      1234567.txt                   # 提出コード
      1234567.json                  # {"problem_id":..., "language":...} （欠損可）
```

Ratingは`Rating`→`NewRating`→`OldRating`の順に取得。Ratingが0・欠損の場合は除外し、標準では`IsRated: false`も除外します。`full_submission_metadata: false`ならmanifest生成時に個別提出JSONを読まずI/Oを抑えます。提出言語はAST実験など必要なときに読み込みます。

## 2. 学習条件の指定

**`configs/training.yaml`**：学習全体のSeedとモデル別設定。

```yaml
seed: 42
codebert:
  pretrained: microsoft/codebert-base
  device: auto
  epochs: 3
  batch_size: 8
  lr: 0.00002
  weight_decay: 0.01
  max_length: 512
  patience: 2
  save_optimizer: false
linear:
  alpha: 10.0
random_forest:
  trees: 200
  min_samples_leaf: 2
```

**`configs/experiments.yaml`**：対象コンテスト、Train/Validation/Testの分割、前処理の種類、モデルの組み合わせ。特定の実験だけ学習条件を変えたい場合は、その実験に次のように追加します。

```yaml
  - name: codebert_raw_5ep
    model: codebert
    features: code_tokens
    preprocessing: []
    training:
      epochs: 5
      batch_size: 4
```

優先順位は**共通設定 → モデル別設定 → 実験ごとの設定**です。別の条件ファイルは`--training-config configs/other_training.yaml`で指定できます。

## 3. 学習時・終了時に保存するもの

すべての学習実行は上書きされない日時付きフォルダに出力されます。

```text
outputs/
  codebert_raw/
    20261112_080000_123456/
      config_snapshot.yaml      # 実行時の条件の写し
      run_info.json             # 実行日時、コンテスト、Seed、使用データ、SHA-256、件数
      history.csv               # EpochごとのLoss・AC・Validation MAEなど
      learning_curves.png       # Train/Validation LossとACの推移
      rating_scatter.png        # Test: 実際のRating vs 推定Rating
      predictions.csv           # Testの全予測結果
      metrics.json              # Test/ValidationのMAE、RMSE、Spearman、AC
      checkpoints/
        epoch_001.pt            # 第1 Epoch終了時のモデル
        epoch_002.pt            # 第2 Epoch終了時のモデル
        epoch_003.pt            # 第3 Epoch終了時のモデル
      best/
        best_epoch.txt          # Validation MAEが最小のEpoch（重複保存を避ける）
  comparison.csv
```

`history.csv`は**各Epochの終了時にも更新**されます。チェックポイントは**各Epoch後に保存**され、`best/best_epoch.txt`が最良のEpochを示します。容量節約のため、既定ではOptimizer状態は保存しません。**中断時に学習状態から厳密に再開するにはOptimizer状態や再開処理が必要で、現在のCLIに再開機能はありません。** `save_optimizer: true`ではOptimizerも保存しますがファイルサイズは大きくなります。

`run_info.json`には使用コンテスト一覧、manifest・splitのファイル名とSHA-256、Train/Validation/Testの件数、分割Seed、学習Seed、条件、実行日時、処理時間、成功/失敗状態、Testの結果を記録します。元データの収集内容自体が変化しうるため、完全再現には元のコードファイル群も保持してください。

### ACの定義（重要）

Ratingは連続値を予測する**回帰**なので、分類Accuracyをそのまま使えません。ここでは**AC = AtCoderの8つのRating色帯が一致した割合（%）**と定義しました。境界は`400, 800, 1200, 1600, 2000, 2400, 2800`です。予測精度の主指標はMAEとし、ACを補助指標として表示します。

- CodeBERTでは、Lossは**訓練データで標準化したRatingのMSE**です。Train ACは更新中の各バッチに対する値、Validation ACはEpoch終了後の評価値です。
- 線形回帰・Random Forest・平均ベースラインは単発の`fit()`で学習するため、**Epochごとの学習曲線は存在しません**。`history.csv`と`learning_curves.png`には最終Train/Validationの**1点のみ**保存します。Lossは元のRating単位のMSE（Rating²）であり、CodeBERTの標準化MSEと直接比較しないでください。
- `rating_scatter.png`の点は**Testセットの提出ごと**です。予測に用いたデータのユーザ分割は全モデルで共通です。

## 4. 研究上の注意

- Train/Validation/Testは**ユーザ単位に分割**し、全モデルで共通の分割を使います。
- TF-IDF語彙や標準化パラメータは**Trainだけでfit**します。
- `common/ast.py`の構造表現はTree-sitterのCSTから名前付きノードを取り出した**AST風表現**です。
- 現在の識別子正規化はライブラリ関数名も変更しうるため、コンパイル可能性は保証されません。
- モデル間の比較では、対象言語やAST解析の失敗によって評価対象が変わらないように確認してください。

## 5. テスト

```powershell
python -m pip install pytest
python -m pytest -q
```

CodeBERTの学習ループは小さなローカル代替モデルでチェックポイント保存やグラフ生成をテストしています。**実際の`microsoft/codebert-base`でのGPU学習・本番AtCoderデータでの動作は未検証**です。

## 6. Matplotlibで結果を画面表示する

学習済みの実験結果は再学習せずにMatplotlibで確認できます。

```powershell
# codebert_raw の最新実行結果を表示（Loss・AC、実Ratingと推定Ratingの散布図）
python -m src.run plot --experiment codebert_raw

# 特定の実行結果を選ぶ
python -m src.run plot --run-dir "outputs/codebert_raw/20261112_080000_123456"

# 画面表示に加えてPNGも保存
python -m src.run plot --experiment codebert_raw --save

# GUIがない環境では、PNGのみ生成
python -m src.run plot --experiment codebert_raw --save --no-show
```

`--save` で `view_learning_curves.png` と `view_rating_scatter.png` を実行フォルダに保存します。もとの学習結果のPNGは上書きしません。`history.csv` は `train_loss`, `valid_loss`, `train_ac`, `valid_ac`、`predictions.csv` は `label_value`, `pred` を使用します。

**ACはAtCoderのRating色帯一致率であり、回帰の数値予測が完全一致した割合ではありません。** CodeBERTのLossは標準化したRatingのMSE、従来モデルのLossは元RatingのMSEなので、モデル間でLossの大きさをそのまま比較しないでください。線形回帰・Random Forestでは学習過程は1点のみです。


## 6. 学習済みモデルから散布図を復元する（全モデル対応）

学習完了時には、モデルにかかわらず `predictions.csv` と `rating_scatter.png` が自動生成されます。既存結果を画面で表示するには：

```powershell
python -m src.run plot --experiment linear_tfidf --save
python -m src.run plot --experiment random_forest_ast --save
python -m src.run plot --experiment codebert_raw --save
```

学習後の処理が中断して `predictions.csv` がない場合は、**再学習せず保存済みモデルから再生成**します。

```powershell
python -m src.run predict --experiment linear_tfidf
python -m src.run predict --experiment random_forest_ast
python -m src.run predict --experiment codebert_raw
python -m src.run plot --experiment linear_tfidf --save
```

過去の特定実行を選択したい場合：

```powershell
python -m src.run predict --run-dir "outputs/linear_tfidf/実行ID"
python -m src.run plot --run-dir "outputs/linear_tfidf/実行ID" --save
```

`predict` は既存の `predictions.csv` を上書きしません。予測復元には保存済みモデル、当時のmanifestとsplit、および元の提出コードが必要です。manifestとsplitのハッシュ値を検証します。線形回帰・Random Forestは信頼できる自身の `model.joblib` のみを使用してください（joblibはpickleを使用します）。

## 7. 実験ごとの対象言語指定とAST非対応言語の自動除外

`configs/experiments.yaml` の **各実験**に `languages` を指定できます。省略時はトップレベルの `languages` を引き継ぎ、トップレベルにも指定がなければ全言語が対象です。`languages: []` はトップレベルの指定を打ち消して全言語を選びます。

```yaml
# languages: [cpp]       # 全実験の既定値（任意）
experiments:
  - name: linear_tfidf
    model: linear
    features: tfidf
    languages: []        # Perlなども含め、全言語を使用

  - name: random_forest_ast
    model: random_forest
    features: ast_statistics
    languages: [cpp, python]  # C++とPythonのみ
```

`features: ast_statistics` や `ast_tokens` の実験、およびコメント除去・識別子正規化の前処理ではTree-sitterを使います。これらの実験では、**構文解析器が用意されていない言語（例: Perl）を自動で除外**します。例えば `languages: []` とすれば、認識できる言語の中からAST解析に対応するものを採用します。元の `.txt` コード本文を事前にすべて解析する方式ではなく、提出言語と利用できる構文解析器の有無で選別します（ソースコード固有の構文エラーを自動除外する機能ではありません）。追加依存が未導入の場合は環境設定エラーとして停止します。

**除外件数・理由・言語**は実験ごとに `outputs/<実験名>/<実行ID>/run_info.json` の `sample_filter` に記録します。`samples_before_filter` と `samples` に前後のTrain/Validation/Test件数を保存します。同じ提出の言語情報は実行中にキャッシュし、重複したJSON読み込みを減らしています。

```powershell
python -m src.run train --experiment random_forest_ast
python -m src.run train --experiment linear_tfidf
python -m src.run compare
```

`comparison.csv` に `dataset_id`（manifest・split・使用サンプルの識別子）を追加しました。**同じ `dataset_id` の実験だけを、同一データ条件下の比較として解釈**してください。異なる `dataset_id` が混在する場合はCLIで警告を表示します。旧バージョンの実験は `dataset_id: unknown` と表示されるため、そのまま比較できると断定しません。AST実験と非AST実験の対象提出が異なる場合、MAEやACの差にはデータ構成の違いも影響します。

`predict` は保存した実験設定を再利用し、学習時と同じ対象サンプルを選んで予測を復元します（新バージョンで学習した実験ではサンプルID・ラベルの指紋も照合）。

## 100コンテスト・固定25エポック一括実験

言語別実験を行わず、同一の混合言語データセットで全モデルを比較する場合は、`run_all_25ep.bat` を実行します。詳しくは [README_HALF_DAY.md](README_HALF_DAY.md) を参照してください。Early Stoppingは無効です。
