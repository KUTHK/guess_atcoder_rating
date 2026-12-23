"""CST-derived syntax features (Tree-sitter; AST-like named-node view)."""
from collections import Counter
from functools import lru_cache


def language_name(raw):
    """Map AtCoder language labels to Tree-sitter grammar names.

    Match the language prefix rather than compiler names: "C (Clang ...)"
    and "C (GCC ...)" must both resolve to "c".
    """
    import re

    name = (raw or "").strip().lower()
    if name.startswith(("c++", "cpp", "g++", "clang++")):
        return "cpp"
    if name.startswith(("c#", "csharp", "c_sharp")):
        return "csharp"
    if name.startswith(("python", "pypy")):
        return "python"
    if name.startswith("javascript"):
        return "javascript"
    if name.startswith("java"):
        return "java"
    if name.startswith("rust"):
        return "rust"
    if name.startswith(("golang", "go ")) or name == "go":
        return "go"
    if re.match(r"^c(?:89|90|99|11|17|23)?(?=\s|\(|$)", name):
        return "c"
    raise ValueError(f"Unsupported or missing language for syntax parsing: {raw!r}")


@lru_cache(maxsize=16)
def parser_for(language):
    try:
        from tree_sitter import Language, Parser
        if language == "cpp":
            try:
                import tree_sitter_cpp
            except ImportError:
                pass
            else:
                return Parser(Language(tree_sitter_cpp.language()))
        from tree_sitter_language_pack import get_language
    except ImportError as exc:
        raise RuntimeError("AST experiments require: pip install -r requirements-ast.txt") from exc
    return Parser(get_language(language))


def parse(code, language):
    return parser_for(language_name(language)).parse(code.encode("utf-8"))


def walk(root):
    """Yield named nodes with their nesting depth (non-recursive)."""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node.is_named:
            yield node, depth
        stack.extend((child, depth + 1) for child in reversed(node.children))


def tokens(code, language):
    tree = parse(code, language)
    return " ".join(node.type for node, _ in walk(tree.root_node))


def statistics(code, language):
    tree = parse(code, language)
    count = Counter()
    depth = 0
    for node, d in walk(tree.root_node):
        count[node.type] += 1
        depth = max(depth, d)
    return {"node_count": sum(count.values()), "max_depth": depth,
            "has_error": int(tree.root_node.has_error),
            "loop_count": sum(v for k, v in count.items() if any(x in k for x in ("for_statement", "while_statement", "for_in_clause"))),
            "branch_count": sum(v for k, v in count.items() if "if_statement" in k or "switch_statement" in k),
            "call_count": sum(v for k, v in count.items() if "call_expression" in k or k == "call"),
            "function_count": sum(v for k, v in count.items() if "function_definition" in k or "method_declaration" in k),
            "line_count": code.count("\n") + 1,
            "char_count": len(code)}
