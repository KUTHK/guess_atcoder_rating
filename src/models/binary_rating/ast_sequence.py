"""C++ AST pre-order named-node sequence for raw-vs-AST transformer comparisons.

This is a *structural representation*, not the original C++ text and not
AST statistics. It contains node type names only. Requires a real C++ parser.
"""
from __future__ import annotations


def cpp_parser():
    errors = []
    for package in ("tree_sitter_language_pack", "tree_sitter_languages"):
        try:
            module = __import__(package, fromlist=["get_parser"])
            return module.get_parser("cpp"), package
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            errors.append(f"{package}: {exc}")
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_cpp
        language = Language(tree_sitter_cpp.language())
        try:
            parser = Parser(language)
        except TypeError:
            parser = Parser()
            parser.language = language
        return parser, "tree_sitter_cpp"
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        errors.append(f"tree_sitter_cpp: {exc}")
    raise RuntimeError("A real Tree-sitter C++ grammar is required for AST input. "
                       "Install: pip install tree-sitter tree-sitter-cpp. Details: "
                       + "; ".join(errors))


def to_ast_text(code: str, parser, max_nodes: int = 4096):
    """Return space-separated named node types and parsing diagnostics.

    Uses iterative DFS and a strict positive node count; no silent fallback to
    raw text if parsing fails. Node types include constructs, not identifiers.
    """
    if max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    root = parser.parse(code.encode("utf-8", errors="replace")).root_node
    if root is None:
        raise ValueError("C++ AST parser did not return a root node")
    stack = [root]
    names = []
    while stack and len(names) < max_nodes:
        node = stack.pop()
        if node.is_named:
            names.append(node.type)
        stack.extend(reversed(node.named_children))
    if not names:
        raise ValueError("No named C++ AST nodes found")
    return " ".join(names), {"has_error": bool(root.has_error),
                             "nodes_written": len(names), "node_limit_hit": bool(stack)}
