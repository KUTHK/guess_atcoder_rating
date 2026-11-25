# C++学習データ20,000件：AtCoder色帯別件数

分類の学習データ（Train）だけを8色帯に分け、提出コード件数と割合を可視化します。
**ユーザー人数ではなく提出件数**です。また、AtCoderの「灰（Gray）」は0～399で、「白」はAtCoder公式の8色区分の名称ではありません。

## ファイルの配置

`plot_train_color_counts.py` と `run_plot_train_color_counts.bat` を `skill_pipeline` の直下に配置します。従来の可視化コードや結果は上書きしません。

## 実行

PowerShell:

```powershell
.\run_plot_train_color_counts.bat
```

Pythonから実行:

```powershell
python .\plot_train_color_counts.py --source .
```

結果を含むZIPを直接読み込むこともできます。

```powershell
python .\plot_train_color_counts.py --source ".\analysis_results.zip"
```

既存結果の一部だけを使いたければ `--source ".\outputs"`、または `--source ".\outputs\color_raw_rf_cpp20000\実験日時\label_distribution.csv"` を指定してください。

必要ライブラリ：`numpy`、`matplotlib`。

```powershell
python -m pip install numpy matplotlib
```

## 出力

`plots_train_color_counts/`

- `01_train_color_counts.png`: 8色別の件数（線形軸、発表用）
- `02_train_color_counts_log.png`: 少数クラスが見える対数軸
- `03_train_high_rating_counts.png`: 青・黄・橙・赤の拡大
- `train_color_counts.csv`: 各クラスの件数と割合

**色別の件数は入力ZIPのCSVから読み込み、スクリプト内で固定値を使っていません。**

入力として、`color_raw_rf_cpp20000` もしくは `color_classification` の実験フォルダにある `label_distribution.csv` のうち、Train件数合計が20,000件のものを使用します。データは再学習しません。ZIP内に複数のデータセットがある場合は専用の`color_raw_rf_cpp20000`を優先します。

## 元データからの確認値

| 色 | 件数 |
| --- | ---: |
| 灰 | 3736 |
| 茶 | 3850 |
| 緑 | 5352 |
| 水 | 3677 |
| 青 | 2149 |
| 黄 | 1059 |
| 橙 | 121 |
| 赤 | 56 |

※ 2026-11-18に提供された `analysis_results(7).zip` 中の C++ Raw RF 8色分類 Train 20,000件から確認。
