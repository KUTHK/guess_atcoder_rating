# C++・20,000件・CodeBERT回帰（RMAEを損失関数として直接最適化）

## 研究タスク

**以前の8色分類とは完全に別の、連続値Ratingを直接推定する回帰実験**です。コードからAtCoder Rating（例：832.6）を1つ出力します。クラスタリングはしません。モデルは **microsoft/codebert-base のみ**。

| 条件 | 値 |
|---|---|
| 言語 | C++のみ |
| データ | 完了済み `study_cpp_n20000_L256__codebert_raw` の固定提出ID |
| 対象 | ABC050〜ABC149、100コンテスト |
| Train | 20,000件 |
| Validation / Test | 800件 / 800件 |
| モデル | CodeBERT + Dropout + 回帰ヘッド `Linear(768,1)` |
| 入力 | C++生コード、256トークンで切り捨て |
| 学習 | **25エポック固定**、Early Stoppingなし |
| 学習損失 | **RMAE Loss（Train中央値ベースラインのMAEで正規化したMAEを逆伝播）** |
| エポック選択 | **Validation RMAEが最小**のチェックポイント |
| 最終Test | その最良チェックポイントで1回だけ評価 |
| 副指標 | MAE、RMSE、Spearman相関 |

元のTrain/Valid/Testのユーザ単位分割を維持し、`manifest`・`selection`を再生成したり再スクレイピングしたりしません。`dataset_id`と提出件数を検査し、不一致なら停止します。旧実験出力に上書きしません。

## 今回のRMAEの**明示的な定義**

RMAE（relative mean absolute error）は文献によって複数の定義があるため、**基準モデルに対する比率**に固定します。

\[
\mathrm{MAE}(y,\hat y)=\frac1N\sum_{i=1}^N |y_i-\hat y_i|,
\qquad
\mathrm{RMAE}=\frac{\mathrm{MAE}(y,\hat y)}{\mathrm{MAE}(y,\tilde y)}.
\]

- `\tilde y` は **Trainに含まれる20,000件のRating中央値をすべての提出に予測するベースライン**です。
- Val/Testそれぞれについて、基準モデルのMAEを同一split上で測定して分母にします。Train以外のRatingを基準モデルの予測値の決定には使用しません。
- RMAE < 1：ベースラインより小さいMAE。RMAE = 1：同等。RMAE > 1：より大きい誤差。
- **これはMAEを元データ平均で割るRMAEや、サンプルごとにRatingで割るMAPEではありません。** Ratingが0付近でも扱いやすい定義です。
- **今回の修正版では、RMAEを学習時の損失関数そのものとして利用します。** 前回の「MSEで学習し、Validation RMAEでエポックを選択するだけ」の実装ではありません。
- ただし、**分母は固定の正の定数なので、RMAEの最小化とMAEの最小化は数学的に同じ最適解を持ちます。** 損失の定数倍が勾配の大きさに影響するため、学習率などを固定した場合の最適化軌跡が完全一致するとは限りません。
- **学習時の分母とValidation/Testの分母を分けます。** 学習時はTrainサンプルだけで計算した固定の基準MAEを用います。Validation/TestのRMAEは、そのスプリットに対する同じTrain中央値ベースラインのMAEで割ります（エポック選択と評価のみ）。
- `rating_metrics`では`baseline_mae == 0`なら評価不能として明示的にエラーにします。

### 学習に実際に使うLoss

TrainのRating中央値を $m_{train}$ として、**学習開始前に**分母を1度だけ計算します。

$$
D_{train} = \frac{1}{N_{train}}\sum_{i\in Train}|y_i-m_{train}|.
$$

各ミニバッチの予測に対して、次の損失を `loss.backward()` に直接渡します。

$$
\mathcal{L}_{RMAE}(\theta; B) = \frac{\frac{1}{|B|}\sum_{i\in B} |\hat y_{\theta,i}-y_i|}{D_{train}}.
$$

実装内部では数値安定性のためRatingをTrainの平均・標準偏差で標準化してモデルに入力しますが、上式と**等価になるように予測誤差を元のRating単位へ戻した倍率**を適用しています。

```python
# pred_norm, target_norm = (rating - train_mean) / train_std
train_denominator = mean(abs(train_rating - train_rating_median))
loss = mean(abs(pred_norm - target_norm)) * train_std / train_denominator
loss.backward()  # MSEではなくRMAEに対して勾配を計算
```

Train分母は**ミニバッチやエポックで再計算せず一定**です。したがって、個々のバッチに灰色ユーザが少ないことなどで分母が変動しません。`D_train=0`のときは学習を開始しません。


参考：Davydenko & Fildes (2013)、[Reich et al. (2017) *Case study in evaluating time series prediction models using the relative mean absolute error*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5270768/)、[ADAM forecast evaluation metrics](https://openforecast.org/adam/errorMeasures.html)。

## パッチの導入

`skill_pipeline/` 直下へZIPを展開し、以下が追加されるようにします。

```text
skill_pipeline/
  src/codebert_rmae_regression.py
  configs/codebert_cpp20000_rmae.yaml
  run_codebert_cpp20000_rmae_check.bat
  run_codebert_cpp20000_rmae.bat
  tests/test_codebert_cpp20000_rmae.py
  README_CODEBERT_CPP20000_RMAE.md
```

**前提**：以前のクラスタリング比較パッチにある `src/cluster.py` と `src/cluster_sizes.py` を使用します。これらの既存コードは今回のZIPでは変更しません。

主な依存パッケージ：

```powershell
python -m pip install torch transformers numpy pandas scipy matplotlib pyyaml scikit-learn joblib
```

`joblib`は以前の`src.cluster`のインポートに必要な可能性があるため、以前のImportErrorを再発させないよう依存に含めています。

## 実行手順（PowerShell）

### 1. データセット確認（学習しない）

```powershell
.\run_codebert_cpp20000_rmae_check.bat
```

確認対象：

```text
outputs/study_cpp_n20000_L256__codebert_raw/20261115_034914_576037/run_info.json
```

自動検出できない場合は、明示的な参照を指定してください。

```powershell
.\run_codebert_cpp20000_rmae_check.bat `
  --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
```

このモードではレーティングとユーザ分割を確認し、Tokenizeやモデル学習・成果物書き込みは実施しません。

### 2. CodeBERT・回帰モデルを25エポック学習

```powershell
.\run_codebert_cpp20000_rmae.bat `
  --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037"
```

初期値は`configs/codebert_cpp20000_rmae.yaml`で指定します。GPUメモリ不足なら`batch_size: 4`に変更できますが、学習条件が異なることを記録してください。

デフォルトでは実行日時を含む新規出力先を作り、旧モデルのcheckpointと別管理します。実行を中断した場合は旧モデルのcheckpointを自動継続する機能はありません。**各エポックをすべて保存するのではなく、Validation RMAE最小の重みだけ**を`best_model.pt`に保存します。

## 成果物

```text
outputs/codebert_cpp20000_rmae/<実行日時>/
  run_info.json                  # データセットID、提出IDハッシュ、設定、実行状態
  history.csv                    # 25エポックのTrain RMAE Loss、Validation RMAE/MAE/RMSE
  learning_curves.png            # Train/Valid RMAE、Valid MAE、Valid RMSE
  best_model.pt                  # Validation RMAE最小の重み
  best_validation_metrics.json
  predictions.csv                # テスト提出ごとの真Rating・予測Rating・絶対誤差
  metrics.json                   # Test RMAE、MAE、RMSE、Spearman、TrainのRMAE分母など
  rating_scatter.png             # 実Rating・予測Ratingの散布図
```

既存の回帰 `study_cpp_n20000_L256__codebert_raw` のTest MAE 421.41は上書きしません。**前回のRMAE評価専用パッチを既に展開した場合は、今回のZIPで同名6ファイルを上書きしてください。** 学習開始前にコンソールに `TRAIN: RMAE loss = batch MAE / Train-median baseline MAE` と表示されることを確認します。

既存の回帰実験との比較では、Epochが**前回10→今回25**となり、今回の正規化方式と最適化目的も変わるため、MAEの差だけで「RMAEによる効果」と断定できません。RMAEとMSEの効果を厳密に比較する場合は、それ以外の条件を揃えた再実験が必要です。

### テスト

```powershell
python -m pytest -q tests/test_codebert_cpp20000_rmae.py
```

テストは合成データ・RMAE損失の勾配の数値検証・模擬Transformerでの短い学習を行います。実機の20,000件のCodeBERT学習はこの配布段階では未実施です。
