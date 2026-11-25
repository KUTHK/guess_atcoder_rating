# 100コンテスト一括実験：データ参照先の修正

## 今回のログの原因

- `Manifest: 2 contests`：現在のmanifestは100コンテスト分ではなく2コンテスト分。
- `Data directory not found: ...\skill_pipeline\data`：データ保存先が見つからない。
- `unsupported_ast: 25933`：今回の条件ではmanifestに言語名を格納していないため、提出ごとの `.json` をデータディレクトリから取得する必要がある。`data/` が欠けると空文字列になり、すべてAST非対応として扱われてしまう。

**このパッチは元のAtCoderデータを生成・ダウンロードしません。100コンテスト分の実データが存在することが前提です。**

## 変更するファイル

- `src/common/data_location.py` — 新規。`data_dir` と `--data-dir` を統一して解決し、存在しない場合は分かりやすく失敗する。
- `src/prepare_100.py` — `--data-dir` オプションを追加。
- `src/halfday.py` — `--data-dir` オプションを追加。実験開始前に要求コンテスト数、メタデータ、ソースファイルを検証する。`required_contests` が未指定の場合は100。
- `run_all_25ep.bat` — 第1引数でデータ保存先を受け取り、準備と全モデル学習に渡す。
- `preview_25ep.bat` — 第1引数でデータ保存先を受け取る。

この差分ZIPには `configs/halfday.yaml` を含めていません。自分のエポック数やBatch Sizeなどの既存設定を保持できます。

## 最初に実データの保存先を探す

PowerShellで `skill_pipeline` に移動後：

```powershell
Test-Path .\data
Get-Content .\artifacts\latest_manifest.txt
Get-ChildItem D:\university\TakataLab\research -Filter metadata.json -File -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 10 -ExpandProperty DirectoryName
```

`metadata.json` がある各コンテストフォルダをまとめて格納している **親フォルダ** が `data_dir` です。

期待する構造（例）：

```text
D:\datasets\AtCoder\
  abc100\
    metadata.json
    userA\
      123456.txt
      123456.json
  abc101\
    metadata.json
    ...
  ...
```

### 方法A：バッチに保存先を渡す（おすすめ）

```powershell
python -m src.prepare_100 --config configs/halfday.yaml --data-dir 'D:\datasets\AtCoder'
.\preview_25ep.bat 'D:\datasets\AtCoder'
.\run_all_25ep.bat 'D:\datasets\AtCoder'
```

### 方法B：設定ファイルに記載する

`configs/halfday.yaml` の冒頭を次のようにします。

```yaml
data_dir: 'D:/datasets/AtCoder'
required_contests: 100
```

その後：

```powershell
python -m src.prepare_100 --config configs/halfday.yaml
.\preview_25ep.bat
.\run_all_25ep.bat
```

`data_dir` が既存の正しいパスになっていれば、manifestとsplitの作成・再利用の後に、一括学習へ進みます。通常BERTとCodeBERTは従来どおり固定エポックでEarly Stoppingを使用しません。

## 100コンテストの実データがない場合

`prepare_100` はコンテストデータをダウンロードしません。指定先に `abc数字` 形式で `metadata.json` が存在するコンテストが100件必要です。100件ない場合、明確なエラーにより停止します。

ABC以外のコンテストを含める場合は、既存の `configs/contests_100.txt` に100件のコンテストIDを1行ずつ指定してください。

## 再現性と安全性

- 既存のmanifest、split、学習結果は削除・上書きしない。
- 100件未満のmanifestで意図せず学習を始めない。
- 提出メタデータファイルがない場合は `missing_language_metadata` として集計し、全件除外なら例示付きで停止する。
- 選ばれた提出の `.txt` ソースが存在するか、モデルを起動する前に確認する。
- 全モデルのTrain/Validation/Testの提出IDは従来どおり一致させる。

## テスト

変更箇所について33件が成功。全テストは重いモデル関連の実行中に時間制限に達したため、全件成功とはしていません。実際のWindowsでの `.bat` 実行および実データ100コンテストの全モデル学習は未実施です。
