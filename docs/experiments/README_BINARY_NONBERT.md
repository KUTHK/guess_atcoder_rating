# C++限定・Rating 400未満 vs 400以上（BERTなし）

既存の `skill_pipeline` に **新規ファイルだけ** を追加するパッチです。生コード・ASTの差と、Trainデータ数による性能変化を調べます。

## 「2値分類」と「2クラスタ」は別

- **教師あり2値分類**：Trainの正解Ratingをラベル化（灰色: Rating <400 → 1、非灰色: Rating >=400 → 0）して、Logistic Regression / Random Forest / MLPを学習します。
- **教師なし2クラスタリング**：Trainコードから抽出した特徴だけで `MiniBatchKMeans(n_clusters=2)` を学習します。**fit時にRatingは渡しません。** 結果のクラスタ0/1は意味を持たないため、Trainの実際の灰/非灰ラベルだけを使い、クラスタとラベルをハンガリアン法で1対1に対応づけます。Testではクラスタ番号を元に灰/非灰の判定を行います。ARI・AMIは対応付けに依存しない生クラスタ番号で計算します。

### 入力表現

| 表現名 | 内容 | 対象 |
|---|---|---|
| `raw_tfidf` | C++生コードの単語1〜2-gramからTF-IDF | 生コード |
| `ast_nodes_tfidf` | Tree-sitterで解析したASTノード種別列の1〜2-gram TF-IDF | AST |
| `ast_stats` | ASTのノード種別頻度・深さ・葉の割合等を特徴量化 | AST |

生コードとASTで同じアルゴリズムを利用しますが、入れる特徴の種類が変わるため、性能差は前処理・表現形式・情報量の違いの複合効果です。既存のAST-Random Forest回帰とは別タスクです。ASTの構文解析エラーの件数は標準出力に記録されます。

### データ

- **C++のみ**、既存 `study_cpp_n6000_L256__*`・`study_cpp_n12000_L256__*`・`study_cpp_n20000_L256__*` の保存済み提出IDを利用（`src.cluster_sizes.load_reference`）
- Train 6,000 / 12,000 / 20,000、Validation 800、Test 800。Val/Test提出IDとRatingの一致を検証
- ユーザ単位分割の検証処理は `src.cluster_sizes.check_paired` を利用。Train選択が入れ子でなければ警告
- TF-IDFや標準化器は**各Trainだけでfit**します。Validation/Testはtransformのみ
- 評価時の予測しきい値は教師ありでは scikit-learn の標準設定（確率0.5／最大確率）。Testで選びません
- 再スクレイピング、manifest・splitの更新や追加のデータ選別は行いません

## 配置と依存関係

ZIPを `skill_pipeline` フォルダの直下に解凍します。

```text
src/binary_nonbert.py
configs/binary_nonbert.yaml
run_binary_nonbert_check.bat
run_binary_nonbert_all.bat
run_binary_nonbert_classify.bat
run_binary_nonbert_cluster.bat
run_binary_nonbert_light.bat
tests/test_binary_nonbert.py
README_BINARY_NONBERT.md
```

**既存ファイル** `src/cluster.py`, `src/cluster_sizes.py` が必要です（以前のクラスタリング実験パッチ）。`src.binary_rating` の存在は必須ではありませんが、あれば同じC++ ASTパーサ選択関数を利用します。

必要な依存パッケージ：

```powershell
python -m pip install numpy pandas scipy matplotlib scikit-learn pyyaml joblib tree-sitter tree-sitter-cpp
```

## 実行コマンド（PowerShell）

まず、選択済みの3データセットの整合性を確認：

```powershell
.\run_binary_nonbert_check.bat
```

**教師なしK-means k=2のみ**：

```powershell
.\run_binary_nonbert_cluster.bat
```

**教師あり2値分類（Logistic Regression・Random Forest・MLP）のみ**：

```powershell
.\run_binary_nonbert_classify.bat
```

**軽量で全体比較（Logistic Regression・Random Forest・K-means）**：

```powershell
.\run_binary_nonbert_light.bat
```

**MLPも含む全条件を一括実行**：

```powershell
.\run_binary_nonbert_all.bat
```

同じフォルダに続きの結果を保存するには、最初から共通の `--output-dir` を指定します。

```powershell
.\run_binary_nonbert_cluster.bat --output-dir outputs\binary_nonbert\comparison01
.\run_binary_nonbert_classify.bat --output-dir outputs\binary_nonbert\comparison01
```

保存済みの比較条件に整合性があるか確認し、完了した実験は再学習せずに再利用します。失敗しているモデルのフォルダが残っていたらエラーで止めるので、内容を確認してから対処してください。

生コードだけ・特定規模だけを試すこともできます：

```powershell
python -m src.binary_nonbert --representations raw_tfidf --methods logistic kmeans --sizes 6000
```

自動的に参照実験を見つけられない場合：

```powershell
python -m src.binary_nonbert --check-only `
  --run-dir-6000 'outputs\study_cpp_n6000_L256__codebert_raw\<実行ID>' `
  --run-dir-12000 'outputs\study_cpp_n12000_L256__codebert_raw\<実行ID>' `
  --run-dir-20000 'outputs\study_cpp_n20000_L256__codebert_raw\<実行ID>'
```

## 出力

```text
outputs/binary_nonbert/<実行日時>/
  run_info.json
  comparison.csv
  comparison_macro_f1.png
  comparison_gray_f1.png
  comparison_balanced_accuracy.png
  comparison_test_ari.png
  comparison_test_ami.png
  n6000/
    majority/                     # 多数派分類Baseline
    raw_tfidf/
      feature_pipeline.joblib
      logistic/
        model.joblib
        metrics.json
        predictions.csv
        confusion_matrix.csv
        confusion_matrix_percent.csv
        confusion_matrix.png
      random_forest/
      mlp/                        # 指定した場合のみ、learning_curves.png
      kmeans/                     # cluster_id列、ARI/AMI、Train cluster対応表を保存
    ast_nodes_tfidf/
    ast_stats/
  n12000/
  n20000/
```

`comparison.csv` には、各条件の Test Accuracy、Gray Precision/Recall/F1、Macro-F1、Balanced Accuracy、教師ありのROC-AUC・PR-AUC、K-meansのTest ARI/AMI、対応付け情報、Validation指標、学習実行秒数が保存されます。

### 指標の違い

- **Macro-F1 と Gray F1**：不均衡な灰/非灰の分類に重要です。教師あり分類と、Trainで後対応付けしたK-meansの判定を比較できます。
- **ARI・AMI**：教師なしK-meansの生のクラスタ番号と真の灰/非灰ラベルの一致度を調べる指標です。クラスタ番号の入れ替えに不変です。値が高いほど対応が強いことを示します。
- **Silhouette**：特徴空間でのクラスタ分離度。Ratingが識別できることを保証しません。Trainから最大400件を抽出して補助的に計算します。
- **最頻クラスBaseline**：Trainで多数派のクラスだけを予測するモデル。Baselineより高いAccuracyでも灰F1が改善しなければ有効なモデルとは言い切れません。

ユーザ単位の分割を維持しますが、**同じ問題に対する提出が学習とテストに存在する**可能性があります。これは未知ユーザの評価であり、未知問題への汎化評価ではありません。

## 検証

```powershell
python -m pytest -q tests/test_binary_nonbert.py
```

合成データによる分類・クラスタ学習、AST抽出、既存データ選択の再利用、フォルダ再開をテストしています。実際のAtCoder 20,000件やWindowsでの長時間実行は未検証です。

参考：[scikit-learn MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html)、[ARI/AMI評価](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)。
