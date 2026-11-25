# abc050〜abc149：言語制限 × 入力長調査 × 学習サンプル数比較

このパッチは既存の `skill_pipeline` **直下**に展開する。元の `src/halfday.py`、manifest、split、既存出力は上書きしない。実行時、最新の50コンテストmanifestを参照せず、`abc050`〜`abc149` を正確に含む100コンテストmanifestと、それにSHA-256が一致するユーザ分割ファイルを検索・再利用する。

## 何を比較するか

- **① トークン長調査**：BERT・CodeBERTそれぞれで、実際のtokenizerで特殊トークンを含めた長さを測定。256／512トークンを超える割合、平均・中央値・90/95/99パーセンタイルをCSVに保存。学習はしない。
- **② 学習サンプル数比較**：Train=6,000／12,000／20,000件で、Valid=800件、Test=800件を固定。Trainは `6,000 ⊂ 12,000 ⊂ 20,000` の包含関係を維持。同じ条件ではモデル間で提出コードとユーザ分割を共有する。
- 言語はC++ (`cpp`) を既定に、Python (`python`) も指定可能。同じ言語条件内ではすべてのモデルが同じデータを使うが、異なる言語同士ではデータを一致させる必要はない。**元のユーザ単位分割を継承**し、訓練ユーザがテストに現れることはない。
- AST系のモデルが使えるよう、C++／Python両方でパーサ利用可否を確認する。
- 10エポック固定、Early Stoppingなし。`--epochs 25` で25エポック固定。**実行中に時間で打ち切らない**。

## 導入とコマンド（PowerShell）

```powershell
# 差分ZIPを skill_pipeline のルートに展開
python -m pip install -r requirements.txt -r requirements-codebert.txt -r requirements-ast.txt

# ① 見積もりと件数。最初の言語プール選択に時間がかかり得るが、結果はキャッシュする。
.\preview_language_size.bat

# ② 学習をしないトークン長分析
.\profile_language_tokens.bat

# ③ C++で全モデル、Train 6,000/12,000/20,000、各10エポック（既定）
.\run_language_size.bat --skip-profile

# Pythonの分析＆学習を別に実施する場合（長時間）
.\run_language_size.bat --languages python

# C++とPythonを一括、各25エポック（12時間超の可能性が高い）
.\run_language_size.bat --languages cpp python --epochs 25

# トークン数512にしてTrain6,000件だけ比較（BERTとCodeBERT）
.\run_language_size.bat --languages cpp --sizes 6000 --max-length 512 --models bert_raw codebert_raw --skip-profile
```

### 元データ

`configs/language_size_study.yaml` で指定した `../scraping/AtCoderScraping/data` を参照する。異なる場合は `--data-dir "..\scraping\AtCoderScraping\data"` で上書きできる。元のmanifestを作り直す必要はない。

参照先が異なる、または100コンテストmanifestを自動的に見つけられない場合、既存のログに合わせて以下を指定する。

```powershell
.\preview_language_size.bat --manifest artifacts/manifest_100_002.jsonl --split-file artifacts/splits/manifest_100_002_seed42.json
```

## 記録先

- `outputs/language_size_study/token_profile/token_length_summary.csv`：言語・モデル別の256/512トークン切り捨て率
- `outputs/language_size_study/token_profile/token_length_cdf_*.png`：トークン長の累積分布グラフ（256・512の線入り）
- `outputs/language_size_study/token_profile/token_lengths_*.csv`：サンプルID別のトークン長
- `outputs/language_size_comparison*.csv`：MAE、RMSE、Spearman、色帯ACなどのTest評価値
- `outputs/study_cpp_n6000_L256__bert_raw/<runid>/` など：学習曲線、散布図、チェックポイント、メトリクス
- `artifacts/language_size_study/pool_*.json`：言語制限した最大サンプルを保存。再実行時にキャッシュを使用
- `artifacts/language_size_study/selection_*.json`：各サイズのサンプルID一覧。`dataset_id` によって同一条件内でモデル間の一致を検証できる

既定では、学習とTest評価が**成功した後**に不要なEpochのチェックポイントを削除し、Validation MAEが最良のEpochの `.pt` のみ保存する。全部残す場合は `--keep-all-checkpoints` を指定する。失敗した実験のチェックポイントは削除しない。

成功したモデルは、同じデータセット、学習エポック数、最大トークン長などが一致すれば再利用する（`--force-retrain` で強制再学習）。Testは各ランで最後に一度だけ使用し、最良エポックはValidation MAEで選ぶ。Testでエポックを選ばない。

## 時間と容量

前回の実測（Train=6,000、BERT＋CodeBERT各25エポックで約2.65時間）を基準にすると、C++のみで6,000＋12,000＋20,000件、**各10エポック**ならTransformer学習は約6〜7時間、前処理・tokenizer調査・軽量モデルを含めて**約8〜11時間程度**が目安。必ず半日で終わる保証はない。両言語あるいは25エポック指定では12時間を超え得る。

ただし、Pythonのサンプルが指定上限に達しない場合、そのサイズの実験は欠損として明示し、勝手にサンプル数を減らして同じサイズと見なさない。

## 注意

- このパッチはモデルを追加するものではない。既存の `src/models/` を使って実験を制御する。
- 最初の言語プール作成時は、候補提出の言語メタデータを読み取るため時間がかかる。**2回目以降はキャッシュを使用する**。
- `--profile-only` は独立した監査であり、BERT/CodeBERTのモデル学習は一切しない。
- 一括学習中はEarly Stoppingを行わず、全指定エポックを学習する。
- 初回ダウンロードにネット接続が必要なモデルがある。
