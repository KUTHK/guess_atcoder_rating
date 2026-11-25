
import json
from pathlib import Path
import tree_sitter_cpp
from tree_sitter import Language, Parser

# manifestからC++コードを1件取得
with open("artifacts/manifest.jsonl", encoding="utf-8") as f:
    rows = (json.loads(line) for line in f)
    sample = next(
        row for row in rows
        if "C++" in row.get("language", "")
        or "cpp" in row.get("language", "").lower()
    )

# 元コード
code_path = Path(sample["code_path"])
raw_code = code_path.read_text(encoding="utf-8")

# ASTへ変換
parser = Parser(Language(tree_sitter_cpp.language()))
tree = parser.parse(raw_code.encode("utf-8"))

def get_ast_nodes(node):
    result = [node.type]
    for child in node.named_children:
        result.extend(get_ast_nodes(child))
    return result

ast_code = " ".join(get_ast_nodes(tree.root_node))

# 表示
print("Sample ID:", sample["sample_id"])
print("\n===== 元コード =====")
print(raw_code)
print("\n===== ASTノード列 =====")
print(ast_code)

# ファイルにも保存
out = Path("outputs/ast_comparison")
out.mkdir(parents=True, exist_ok=True)

(out / "raw.cpp").write_text(raw_code, encoding="utf-8")
(out / "ast.txt").write_text(ast_code, encoding="utf-8")

print("\n保存完了:", out)
