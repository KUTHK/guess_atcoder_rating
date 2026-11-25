# C++・512トークン以下限定実験（BERT / CodeBERT × Raw / AST）

100コンテスト `abc050`〜`abc149`、既存manifest・ユーザ分割を**再利用**します。これまでの実験結果は変更しません。元データは `../scraping/AtCoderScraping/data` を参照します。

## 実験の目的

「コードを256トークンで切り詰めていることが、Rating推定精度にどの程度影響しているか」を切り分けます。そのため、**同一の提出コード集合**に対してBERT/CodeBERTそれぞれのRaw・AST入力を比較します。

このパッチの**採用条件**：各C++提出について、次の4つをすべて満たすこと。

1. `BERT(生コード)` のトークン数が512以下
2. `CodeBERT(生コード)` のトークン数が512以下
3. `BERT(ASTノード列)` のトークン数が512以下
4. `CodeBERT(ASTノード列)` のトークン数が512以下

すべて**特殊トークン込み**。`AutoTokenizer(..., truncation=True, max_length=513)` によって512以下/超過を正確に判定します。513は判定に使うだけで、モデルには入力しません。ASTノード列は、既存の `src.common.preprocess.represent` と同じ処理を使用します。

**RawとAST、BERTとCodeBERTはすべて同一のTrain・Validation・Testの提出コード**で比較します。ユーザ単位分割とSeedは既存の100コンテストmanifest/splitに従います。`train_sizes` は `[6000, 12000, 20000]`、Validation / Testは各800件を固定します。Trainは小さい条件から大きい条件への包含関係を維持します。

## 導入

ZIPを `skill_pipeline` のルートへ展開してください。**追加される新規ファイルだけ**で動作します。

```text
skill_pipeline/
  src/short512_study.py
  configs/short512_study.yaml
  prepare_short512.bat
  run_short512.bat
  tests/test_short512_study.py
  README_SHORT512.md
```

前提：以前の `src.language_size_study`、`src.halfday`、`src.models.bert`、`src.models.codebert`、`src.common.preprocess` が使えること。前回のAST版実験を実行できていれば基本的に満たしています。

## 実行コマンド（PowerShell）

**1. 最初に採用できる件数を調査・キャッシュ**：

```powershell
.\prepare_short512.bat
```

初回は候補を大量に確認するため、**時間がかかります**（C++言語判定・トークン長・AST解析）。対象件数に達する前に候補が尽きた場合は、何件採用できたか出力します。途中で中断しても、判定済みの提出はSQLiteに保存され、次回の再チェックを省略します。候補一覧自体も `jsonl.gz` でキャッシュされます。

**2. 512トークンで4モデルを一括実行**：

```powershell
.\run_short512.bat --lengths 512
```

**3. 入力長の影響だけを調べる（同一データで256と512を比較）**：

```powershell
.\run_short512.bat --lengths 256 512
```

256/512の比較時は、同じ512トークン以内のデータセットを使用します。これまでの「全データ・256トークン」の実験結果との直接比較ではありません。

**まず小規模に確認する場合**：

```powershell
.\run_short512.bat --sizes 6000 --lengths 512
```

これでは候補上限が6,000件基準になるため、その後20,000件の実験を実施すると、より大きい候補プールを別途作ります。最終的にはデフォルトの全3サイズで一度準備しておく方が再利用効率がよいです。

**採用数が足りない場合**：

```powershell
.\prepare_short512.bat --candidate-factor 24
.\run_short512.bat --candidate-factor 24 --lengths 512
```

大きな候補プールを選び直すため、処理時間と一時メモリ使用量が増えます。元manifestを再生成する必要はありません。判定済みトークン長のSQLiteは再利用します。20,000件未達の場合、その条件は自動的にスキップされ、件数を勝手に減らして「20,000件」として扱いません。

**GPUメモリ不足の場合**：`configs/short512_study.yaml` の `training.bert.batch_size` と `training.codebert.batch_size` を4から2へ下げます（512では8GB GPUに負担が大きい可能性があります）。

## 学習条件

| 項目 | 既定 |
|---|---|
| 入力言語 | C++のみ |
| コンテスト | abc050〜abc149 |
| Train件数 | 6,000 / 12,000 / 20,000 |
| Validation・Test | 800・800（全モデル・サイズで固定） |
| Raw/AST | 全4モデルで512以下の同一データ |
| モデル入力トークン長 | **512**（`--lengths 256 512`も可） |
| Batch Size | 4（RTX 2070 8GBを想定した控えめな初期値） |
| Epoch | 10固定、Early Stoppingなし |
| 評価モデル選択 | Validation MAE最良のEpoch。Testで選ばない |
| 既存manifest / split | 変更しない |

全サイズ×全4モデル×512だけでも12回学習します。256も含めると24回です。以前の8GB GPUでの測定値を単純に流用できないため、半日以内の終了は保証できません。10エポックが完了するまで途中終了しません。

## 出力

```text
artifacts/short512_study/
  cpp_candidates_*.jsonl.gz      # 提出ID候補の一覧。次回から再スキャン不要
  decisions_cpp_*.sqlite         # モデル4条件の判定結果とトークン数。中断再開可
  accepted_cpp_*.json            # 512以下の選択済み提出
  samples_cpp_<N>_<ID>.json      # 各Train件数の固定サンプルID
  audit_*.json                   # 選定条件、コンテスト、判定数
outputs/
  short512_cpp_n6000_L512__bert_raw/<実行ID>/
  short512_cpp_n6000_L512__bert_ast_tokens/<実行ID>/
  short512_cpp_n6000_L512__codebert_raw/<実行ID>/
  short512_cpp_n6000_L512__codebert_ast_tokens/<実行ID>/
  ...
  short512_comparison*.csv       # Test MAE, RMSE, Spearman, 色帯ACなど
```

各モデルのフォルダに、Loss/色帯AC学習曲線、予測Rating散布図、`history.csv`、`predictions.csv`、`run_info.json` が出力されます。既存の学習が完了済みなら、サンプルIDと学習条件が一致する場合だけスキップします。チェックポイントは、学習成功後に最良Epochだけ残します（`--keep-all-checkpoints` なら全部残す）。

## 研究上の注意

- 512トークン以下という選別により、短いコードや簡単な問題へデータ分布が偏る可能性があります。以前の「全データ・256」のMAEと直接比較して「512の方が優れている」とは結論できません。
- 4条件共通の512トークン基準は**厳しい**ため、20,000件を確保できない可能性があります。特にASTノード列をサブワード化すると、Rawより長くなる場合があります。
- 実験対象は単一提出ごとのRating推定です。問題難度やRating分布を管理する実験は別途検討してください。
- 元の `.txt` / `.json` を編集すると、キャッシュされた判定と整合しなくなります。データの内容を変更した場合は `artifacts/short512_study/` 内の対応するキャッシュを退避してから再抽出してください。

## テスト

```powershell
python -m pytest -q tests/test_short512_study.py
```

このパッチのテストはトークン境界、4条件の共通サンプル、キャッシュ再利用、モデル間の評価ID統一を対象にしています。Windows / RTX 2070での長時間学習と実際の全100コンテスト処理は未検証です。
