# C++・20,000件のAtCoder 8色教師あり分類

本パッチは既存の`src.classify_colors`を**そのまま呼び出すだけ**の実行用バッチです。新しい学習ロジックはありません。以前の混合言語6,000件のデータではなく、完了済みC++20,000件の固定選択IDを使います。

## 対象

- `outputs/study_cpp_n20000_L256__codebert_raw/20261115_034914_576037/run_info.json`
- データセットID：`62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4`
- `run_info.json` に記録されたサンプル数：Train 20,000、Validation 800、Test 800
- 元データ：C++、ABC050〜ABC149、100コンテスト
- 教師あり8クラスのRating区分（灰0〜399、茶400〜799、緑800〜1199、水1200〜1599、青1600〜1999、黄2000〜2399、橙2400〜2799、赤2800以上）
- 学習器：既存の `src.classify_colors` が実装している7モデル（Majority, TF-IDF+LogisticRegression, AST+LogisticRegression, AST+RandomForest, AST+MLP, BERT, CodeBERT）

## セットアップ

本ZIPのBATファイル2つを、`skill_pipeline`ルートに追加します。**以前配布した `src/classify_colors.py` と `configs/color_classification.yaml` が必要**です。

```
.\run_color_cpp20000_check.bat
.\run_color_cpp20000_all.bat
```

上記のBATは `--latest-prepared` を使用しません。参照する `run_info.json` とその中の `sample_ids_file` を使うので、別のデータセットを誤って選びにくくなります。

同等のコマンド：

```powershell
python -m src.classify_colors --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037" --check-only
python -m src.classify_colors --run-dir ".\outputs\study_cpp_n20000_L256__codebert_raw\20261115_034914_576037" --models all
```

## 出力と注意点

出力は `outputs/color_classification/<実行日時>/` に、7モデルの `comparison.csv`、色分布、混同行列、学習曲線、予測CSVとして保存されます。`src.classify_colors` の元設定に従い、BERT/CodeBERTは**25エポック固定、Early Stoppingなし**です（最良Validation Macro-F1のチェックポイントでTest評価）。GPUメモリ不足の場合は `configs/color_classification.yaml` のTransformer `batch_size` を4に変更してください。

元の `run_info.json` はユーザのPCに存在する必要があります。指定した実行IDのフォルダがない場合は、BATの `REFERENCE` を実際の完了済み `study_cpp_n20000_L256__...` 実行フォルダに変更してください。

元の回帰モデルの重み・予測Ratingは使用せず、元データのサンプルIDのみ再利用します。今回の構成は **2値分類でもK-meansでもなく、8色への教師あり分類**です。
