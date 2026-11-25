AST言語判定修正パッチ（2026-11-14）

変更ファイル（2件）：
  src/common/ast.py
  src/common/sample_filter.py

適用：ZIPをプロジェクトルートに展開し、同名の2ファイルを更新してください。
既存ファイルのバックアップを推奨します。
manifest/splitや学習済み結果を削除・再生成する必要はありません。

修正内容：
- C (Clang 3.8.0) も C (GCC ...) と同じ "c" として扱う。
- フィルタ時に毎サンプルの生の言語名を検証し、同じ正規化済み名の
  他サンプルのキャッシュ結果によって誤通過しないようにする。
- AST非対応言語の除外件数・理由を引き続き記録する。

実行：
  python -m src.run train --experiment random_forest_ast

単体テスト（pytestが入っている場合）：
  python -m pytest tests/test_ast_language_names.py -q

注：AST解析ライブラリが使えるWindows実環境での全件学習は未確認です。
