# C++限定：Rating 400未満 vs 400以上の教師あり2値分類

## 目的

前回の8色分類では高Rating色のサンプルが極端に少なく、8クラスを安定的に評価できませんでした。そこで次のラベルを**提出ごとの真のRating**から作り、BERT/CodeBERTで直接2値分類します。

- **1（Gray、陽性）**：`Rating < 400`（0〜399）
- **0（Non-gray、陰性）**：`Rating >= 400`

**既存の回帰モデルの予測を400で区切る方法でも、K-meansを事後対応付けする方法でもありません。** `2`出力の分類ヘッド + `CrossEntropyLoss` で教師あり学習します。

## 実験条件

| 条件 | 値 |
|---|---|
| 言語 | C++ **のみ**（選択された各提出の `language` も検証） |
| 対象コンテスト | 既存のC++実験で選択した100コンテスト（通常 abc050〜abc149） |
| Train件数 | **6,000 / 12,000 / 20,000** |
| Validation・Test | それぞれ固定 **800 / 800**。3条件で提出IDが完全一致することを検証 |
| モデル | BERT、CodeBERT |
| 入力表現 | Raw（元のC++コード）、AST（C++ ASTのノード種別を深さ優先前順で直列化） |
| 条件数 | **3データ数 × 2モデル × 2表現 = 12条件** + 多数派ベースライン3条件 |
| 最大入力長 | **256 tokens**（既存実験と統一） |
| Epoch | **10固定**（Early Stoppingなし、各EpochでValidationを測定） |
| 最良重みの選択 | Validation **Macro-F1最大**、同点時はValidation Loss最小 |
| Test評価 | 最良チェックポイントに対して最終的に一度のみ |
| 分類しきい値 | 灰である確率 `p >= 0.5` |
| 損失関数 | Trainのクラス数だけから重みを計算した**重み付きCrossEntropy**（Raw/AST間は同じ重み） |
| seed | 42 |

**チェックポイント**：`save_all_checkpoints: false` の場合も `best.pt` と `last.pt` の2ファイルは必ず保存します。すべてのEpochを保存する場合のみ `save_all_checkpoints: true` にします。いずれにもOptimizer/Scheduler/RNG状態を含みます。詳細は `README_BINARY_CHECKPOINTS.md` を参照してください。

**ASTとは**：今回の`*_ast`は、ソースコードをTree-sitterのC++構文木に変換し、`translation_unit function_definition ...` のような**named node type列**をBERT/CodeBERTへ入力するものです。生コードやASTの統計特徴量を入力するものではありません。以前のAST-BERT/AST-CodeBERTで使用した直列化仕様と完全一致する保証はありません。前回と厳密に比較したい場合はAST直列化方式も統一してください。

## ファイルを配置

パッチZIP内の新規ファイルを `skill_pipeline` の直下に展開してください。既存の実験ソースは変更されません。

```
skill_pipeline/
  src/binary_rating.py
  src/models/binary_rating/__init__.py
  src/models/binary_rating/ast_sequence.py
  src/models/binary_rating/transformer.py
  configs/binary_rating.yaml
  run_binary_check.bat
  run_binary_raw.bat
  run_binary_all.bat
  tests/test_binary_rating.py
  README_BINARY_RATING.md
```

前提として、以前のクラスタリング比較パッチに含まれる `src/cluster.py`、`src/cluster_sizes.py`、`src/cluster_matrix.py` が必要です。このパッチがまだない場合は先に `skill_pipeline_cluster_6000_12000_20000_patch.zip` と `skill_pipeline_clustering_with_confusion_full.zip` を適用してください。C++限定の学習データ選択は、**作成済みの `study_cpp_n6000_L256__*`, `study_cpp_n12000_L256__*`, `study_cpp_n20000_L256__*` の `run_info.json` とそこから参照できる `sample_ids_file` を使います**。元のmanifest/split/選択IDは書き換えません。

依存パッケージ例：

```powershell
python -m pip install numpy pandas matplotlib scikit-learn pyyaml torch transformers tree-sitter tree-sitter-cpp
```

`tree-sitter-language-pack` または `tree-sitter-languages` が既にあり、C++パーサが使用できる場合はそれも利用できます。AST変換でパーサが利用できなければ**エラーとして停止**し、正規表現などの代用品に置き換えません。

## 実行手順

PowerShellからプロジェクトルートで実行：

### 1. 入力チェック（学習なし）

```powershell
.\run_binary_check.bat
```

3サイズの参照先を検証し、Val/Testが完全一致、Train/Valid/Testでユーザ重複がないこと、C++のみであること、灰色/非灰色の件数を確認します。モデルもグラフも作成しません。

### 2. Rawだけ先に学習（6条件）

```powershell
.\run_binary_raw.bat
```

### 3. すべてのRaw/ASTモデルを学習（12条件）

```powershell
.\run_binary_all.bat
```

**注意**：2と3を別々に実行すると、デフォルトでは別の実行日時フォルダが作成され、Rawが再学習されます。1回目の出力フォルダを引き継いでASTだけ追加するには、以下のように**同じ `--output-dir`** を指定します。

```powershell
# 1回目: 出力先を明示してRawのみ
.\run_binary_raw.bat --output-dir outputs\binary_rating\experiment01

# 2回目: 同じフォルダにASTのみ追加。Rawの学習結果は保持
python -m src.binary_rating --models bert_ast codebert_ast --output-dir outputs\binary_rating\experiment01
```

AST版のみ追加する場合に2回目はRawテキストを再学習・再保存しません。ただし各実行で選択済みのソースコードとメタデータの存在を確認します。

### 4. 自動検出できない場合

```powershell
python -m src.binary_rating --check-only `
  --run-dir-6000 "outputs\study_cpp_n6000_L256__codebert_raw\<run-id>" `
  --run-dir-12000 "outputs\study_cpp_n12000_L256__codebert_raw\<run-id>" `
  --run-dir-20000 "outputs\study_cpp_n20000_L256__codebert_raw\<run-id>"
```

`<run-id>` を実際の実行フォルダ名に置き換えてください。`--data-dir "..\scraping\AtCoderScraping\data"` も指定できます。

## 保存先

```
outputs/binary_rating/<実行日時>/
  run_info.json
  class_distribution.csv
  ast_parser_info.json
  comparison.csv
  comparison_macro_f1.png
  comparison_gray_f1.png
  comparison_balanced_accuracy.png
  comparison_roc_auc.png
  comparison_pr_auc_gray.png
  n6000/
    majority/
    bert_raw/
      best.pt                  # Validationで最良の学習状態
      last.pt                  # 最終Epochの学習状態（常に保存）
      model_info.json
      history.csv
      learning_curves.png      # 学習Loss/Accuracy/Validation F1と灰Recall
      confusion_matrix.png    # 実際の灰/非灰 × 予測の灰/非灰
      confusion_matrix.csv
      confusion_matrix_row_pct.csv
      roc_pr_curves.png        # ROC / Precision-Recall
      predictions.csv          # sample_id、Rating、実ラベル、予測ラベル、灰確率
      metrics.json
    bert_ast/
    codebert_raw/
    codebert_ast/
  n12000/
  n20000/
```

`majority/` はTrainで多数派のクラスのみを予測するベースラインです。Testで多数派の「非灰色」しか予測しなくてもAccuracyが高くなり得るため、**主要指標はMacro-F1、灰色のF1、Balanced Accuracy、灰色のPR-AUC（Average Precision）、ROC-AUC**とします。

### チェックポイント保存と空き容量

10Epoch終了まで学習し、Validationで最良だった重みを `best.pt` へ保持します。**デフォルトでは毎Epochの重みをすべて保存しません**（12条件×10Epoch分のBERT重みは大量のストレージを使うため）。各Epochの数値は `history.csv` に記録されます。各Epochの全チェックポイントが必要な場合のみ `configs/binary_rating.yaml` の `save_all_checkpoints: true` を指定してください。

### クラス不均衡

今回の二値分類では、以前の8色分類より「灰色」のデータは多いものの、非灰色が多数派です。Trainのラベルのみからクラス重みを作り、**同じTrainサイズのRaw/AST条件に同一の重みを適用**します。重みなしとの比較をするなら `class_weights: none` に変更し、別の実験として実行してください。テストデータの色分布によって重みを変えることはありません。

### 異なるデータ数の比較

Validation/Testの提出IDとRating教師値を3サイズで検証し、不一致があれば学習前に停止します。6k/12k/20kが入れ子のTrain選択でない場合も警告します。問題の違いや同一ユーザの複数提出による偏りには注意し、再現性を記録します。

## 自動テスト

```powershell
python -m pytest -q tests/test_binary_rating.py
```

本パッチのテストでは外部ダウンロードなしの軽量な模擬Transformerで学習ループを実行しています。**実機RTX 2070での12条件の長時間学習を保証するものではありません。** まず `run_binary_check.bat` で参照元とクラス分布を確認してください。

## 参考文献

- Feng et al. (2020), **CodeBERT: A Pre-Trained Model for Programming and Natural Languages**, EMNLP 2020.
- Tree-sitter Python bindings: https://github.com/tree-sitter/py-tree-sitter
- scikit-learn ROC-AUC: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
- scikit-learn Average Precision: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
