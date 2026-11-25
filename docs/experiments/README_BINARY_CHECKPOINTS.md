# C++二値分類：`best.pt` と `last.pt`（学習状態を含む）

このパッチを `skill_pipeline/` に展開すると、**新しく実行する** C++灰/非灰2値分類のBERT・CodeBERTにおいて、以下の2ファイルを保存します。

```
outputs/binary_rating/<実験日時>/n6000/bert_raw/
    best.pt  # Validation Macro-F1で選択した重み＋Optimizerなどの状態
    last.pt  # 実際の最終エポックの重み＋Optimizerなどの状態
    history.csv
    model_info.json
    metrics.json
```

`n12000`、`n20000`、`bert_ast`、`codebert_raw`、`codebert_ast` も同様です。既存の `best_model.pt` / `last_model.pt` は新規実験では作りません。

## 保存する情報

- モデルの重み（`model_state_dict`）
- AdamWの状態（`optimizer_state_dict`：勾配の移動平均・更新step）
- LR Schedulerの状態（`scheduler_state_dict`）
- AMP GradScalerの状態（`scaler_state_dict`）
- Python、NumPy、PyTorch CPU/CUDAの乱数状態とTrain DataLoaderのシャッフル用generator状態
- エポック、モデル・tokenizer情報、seed、最良Validation Macro-F1など

フォーマットは `skill_pipeline.binary_rating.training.v1` です。`torch.load(..., weights_only=True)` で読み込めるようにしています。

## 実行方法

インストール後、今までどおり実行します。

```powershell
.\run_binary_check.bat
.\run_binary_all.bat
```

追加学習で**最終Epochのファイルを選ぶ**には、親実験ディレクトリ（`run_info.json` のあるフォルダ）を指定します。

```powershell
$source = '.\outputs\binary_rating\<以前の実験日時>'
python -m src.binary_rating --continue-from $source --additional-epochs 10 --checkpoint last --models all
```

`--checkpoint best` を選ぶと `best.pt` から追加学習します。今の引数デフォルトは `best` なので、最終Epochから続けたい場合は **`--checkpoint last` を明示してください**。

### 追加学習について正確に説明すると

- 元実験が**このパッチ以降の新形式**なら、モデル・AdamW・GradScaler・乱数・Trainシャッフル状態を復元します。
- LR Schedulerの進捗はファイルに保存されますが、既存の10Epoch学習の線形減衰は終了時に学習率0となるため、**追加学習では新しい追加Epoch用の線形Schedulerを構成します**。つまり、最初から20Epochとして一括学習した場合と厳密に同じ学習軌跡ではありません。
- `model_info.json` に復元方法が記録されます。
- **旧形式** `best_model.pt`・`last_model.pt`・`checkpoints/epoch_NNN.pt`（重みのみ）も読み込めますが、その場合はAdamW・Scheduler・乱数の復元はできず、従来どおり重みからの追加学習になります。
- 旧実験に最後の重みが存在しない場合、その重みは後から生成できません。`--checkpoint last` はエラーで停止します。
- 元実験のファイル・指標は上書きしません。追加学習は新しい日時のフォルダに保存されます。

## 学習済みモデルを評価・推論するとき

`best.pt` は重み単独のファイルではなく辞書です。重みは次のように取り出してください。

```python
import torch
checkpoint = torch.load('best.pt', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

モデル構造の構築は別途必要です。

## 注意：ディスク使用量

AdamWの状態（1次・2次モーメント）も含めるため、`best.pt` / `last.pt` は以前の重み専用 `.pt` より**かなり大きくなります**。BERT-base級の場合、モデル重み＋Optimizer状態で約1.3 GB/ファイルが目安です。12条件×2ファイルでおよそ30 GB以上の空き容量が必要になる場合があります。保存前に空き容量を確認してください。

## 動作確認

```powershell
python -m pytest -q tests/test_binary_rating.py tests/test_binary_continue.py
```

テストでは小さい模擬Transformerを用いて`best.pt`/`last.pt`の保存・読み込み、AdamWステップ数の継続、レガシーファイル互換性を確認しています。本番のRTX 2070による12条件の連続学習は未実行です。
