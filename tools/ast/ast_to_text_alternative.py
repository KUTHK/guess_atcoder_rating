#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tree-sitter Language Pack でソースコードをASTノード列に変換する。

対応パッケージ（添付 requirements(1).txt に合わせたもの）:
    tree-sitter==0.26.1
    tree-sitter-language-pack==1.25.0

注意:
    使用ライブラリ/バージョンは一致させているが、元の研究プログラムの
    ASTテキスト化ルールは未確認。デフォルトは named node の先行順DFS。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator


LANGUAGES = ("cpp", "python", "java")


def parse_source(source: str, language: str):
    """Language Pack の文法を使い、アップロード環境の tree_sitter で解析する。"""
    try:
        from tree_sitter import Parser
        from tree_sitter_language_pack import get_language
    except ImportError as exc:
        raise RuntimeError(
            "依存ライブラリが見つかりません。"
            " python -m pip install -r ast_to_text_requirements.txt"
            " を実行してください。"
        ) from exc

    # get_parser() の独自ラッパーではなく、同じ requirements の
    # tree-sitter 0.26.1 の Parser/Node 型を利用する。
    parser = Parser(get_language(language))
    tree = parser.parse(source.encode("utf-8"))
    if tree is None:
        raise RuntimeError("構文解析でASTを取得できませんでした。")
    return tree


def iter_ast_nodes(
    root,
    *,
    include_comments: bool = False,
    include_anonymous: bool = False,
) -> Iterator[tuple[str, int]]:
    """親→子・左→右の先行順DFS。既定では名前付きノードのみ列挙する。"""
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        kind = node.type
        if not include_comments and (
            kind == "comment" or kind.endswith("_comment")
        ):
            continue
        yield kind, depth
        children = node.children if include_anonymous else node.named_children
        # stack は後入れ先出しなので reversed でソース順を保つ
        stack.extend((child, depth + 1) for child in reversed(children))


def ast_to_text(
    tree,
    *,
    fmt: str = "sequence",
    include_comments: bool = False,
    include_anonymous: bool = False,
) -> str:
    nodes = iter_ast_nodes(
        tree.root_node,
        include_comments=include_comments,
        include_anonymous=include_anonymous,
    )
    if fmt == "sequence":
        return " ".join(kind for kind, _ in nodes)
    if fmt == "tree":
        return "\n".join("  " * depth + kind for kind, depth in nodes)
    raise ValueError(f"未知の出力形式: {fmt}")


def read_input(path: Path | None, code: str | None) -> str:
    if code is not None:
        return code
    if path is not None:
        return path.read_text(encoding="utf-8-sig")
    if sys.stdin.isatty():
        print(
            "ソースコードを貼り付け、最後に :end だけの行を入力してください。",
            file=sys.stderr,
        )
        lines = []
        for line in sys.stdin:
            if line.strip() == ":end":
                break
            lines.append(line)
        return "".join(lines)
    return sys.stdin.read()


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Tree-sitter Language Pack を使ってソースコードをASTノード列へ変換する。"
    )
    ap.add_argument("file", nargs="?", type=Path, help="入力コードのファイル。省略時は標準入力")
    ap.add_argument("--code", help="直接コードを渡す（fileとは併用不可）")
    ap.add_argument(
        "--language", "-l", choices=LANGUAGES, default="cpp",
        help="解析する言語（既定: cpp）",
    )
    ap.add_argument(
        "--format", "-f", choices=("sequence", "tree"), default="sequence",
        help="sequence: ASTノードの1行テキスト / tree: 階層表示",
    )
    ap.add_argument("--out", type=Path, help="結果の保存先（標準出力にも表示）")
    ap.add_argument("--include-comments", action="store_true", help="コメントのノードも含める")
    ap.add_argument(
        "--include-anonymous", action="store_true",
        help="記号・キーワード等の無名ノードも含める",
    )
    ap.add_argument("--strict", action="store_true", help="構文エラーがあれば変換しない")
    args = ap.parse_args(argv)

    try:
        if args.file is not None and args.code is not None:
            raise ValueError("ファイル指定と --code は同時に使用できません。")
        source = read_input(args.file, args.code)
        if not source.strip():
            raise ValueError("入力コードが空です。")
        tree = parse_source(source, args.language)
        if tree.root_node.has_error:
            warning = "警告: 構文エラー（または解析不能な部分）があります。"
            if args.strict:
                raise ValueError(warning + " --strict により出力を中止します。")
            print(warning, file=sys.stderr)
        result = ast_to_text(
            tree, fmt=args.format,
            include_comments=args.include_comments,
            include_anonymous=args.include_anonymous,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(result + "\n", encoding="utf-8")
            print(f"保存先: {args.out}", file=sys.stderr)
        print(result)
        return 0
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
