#!/usr/bin/env python3
"""C++ソースコードを構文ノード列のテキストに変換するツール。

Tree-sitterの名前付き構文ノードを深さ優先・先行順に走査する。
通常モードではノードの種類のみ出力し、識別子名・数値・コメントは出力しない。

注意: 過去の研究実装の変換関数自体は未確認なので、完全一致は保証しない。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator


def parse_cpp(source: str):
    """UTF-8のC++ソースコードをTree-sitterで構文解析する。"""
    try:
        import tree_sitter_cpp
        from tree_sitter import Language, Parser
    except ImportError as exc:
        raise RuntimeError(
            "依存ライブラリがありません。"
            " 'python -m pip install tree-sitter tree-sitter-cpp' を実行してください。"
        ) from exc

    parser = Parser(Language(tree_sitter_cpp.language()))
    return parser.parse(source.encode("utf-8"))


def iter_named_nodes(root, include_comments: bool = False) -> Iterator[tuple[object, int]]:
    """名前付きノードを親→子、ソース中の順番で列挙する（非再帰DFS）。"""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node.type == "comment" and not include_comments:
            continue
        yield node, depth
        for child in reversed(node.named_children):
            stack.append((child, depth + 1))


def ast_to_text(tree, mode: str, include_comments: bool = False) -> str:
    """構文ノード列、またはインデント付きツリーを返す。"""
    nodes = iter_named_nodes(tree.root_node, include_comments)
    if mode == "sequence":
        return " ".join(node.type for node, _ in nodes)
    if mode == "tree":
        return "\n".join("  " * depth + node.type for node, depth in nodes)
    raise ValueError(f"未対応の出力形式: {mode}")


def get_source(path: Path | None, code: str | None) -> str:
    """引数、ファイル、標準入力のいずれかからコードを読み込む。"""
    if code is not None:
        return code
    if path is not None:
        return path.read_text(encoding="utf-8-sig")

    if sys.stdin.isatty():
        print("C++コードを入力してください。最後に :end だけの行を入力します。", file=sys.stderr)
        lines: list[str] = []
        for line in sys.stdin:
            if line.strip() == ":end":
                break
            lines.append(line)
        return "".join(lines)
    return sys.stdin.read()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="C++コードをTree-sitter構文ノード列のテキストに変換します。"
    )
    source_group = ap.add_mutually_exclusive_group()
    source_group.add_argument("file", nargs="?", type=Path, help="入力するC++ファイル（省略時は標準入力）")
    source_group.add_argument("--code", help="C++コードを直接指定")
    ap.add_argument("--format", choices=("sequence", "tree"), default="sequence",
                    help="sequence: 空白区切りの1行、tree: 階層表示（既定: sequence）")
    ap.add_argument("--out", type=Path, help="変換後のテキストを保存するパス")
    ap.add_argument("--include-comments", action="store_true", help="コメントノードも残す")
    ap.add_argument("--strict", action="store_true", help="構文エラーがある場合は出力せず終了")
    args = ap.parse_args()

    try:
        code = get_source(args.file, args.code)
        if not code.strip():
            raise ValueError("空のコードです。C++コードを指定してください。")
        tree = parse_cpp(code)
        if tree.root_node.has_error:
            message = "警告: 入力コードに構文エラーまたは未解釈の部分があります。"
            if args.strict:
                raise ValueError(message + " --strict が指定されているため中止します。")
            print(message, file=sys.stderr)
        converted = ast_to_text(tree, args.format, args.include_comments)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(converted + "\n", encoding="utf-8")
            print(f"保存しました: {args.out}", file=sys.stderr)
        print(converted)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
