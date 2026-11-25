"""Regression checks for compiler variants and AST sample selection."""
import sys
import types
from pathlib import Path

import pytest
from src.common.ast import language_name
from src.common.dataset import Sample
from src.common import sample_filter


@pytest.mark.parametrize("raw,expected", [
    ("C (Clang 3.8.0)", "c"),
    ("C (GCC 9.2.1)", "c"),
    ("C11 (GCC 9.2.1)", "c"),
    ("C++17 (GCC 9.2.1)", "cpp"),
    ("C++ (Clang 3.8.0)", "cpp"),
    ("C# (Mono)", "csharp"),
    ("Python (3.11)", "python"),
    ("PyPy3", "python"),
    ("JavaScript (Node.js)", "javascript"),
    ("Java (OpenJDK)", "java"),
    ("Go (1.20)", "go"),
    ("Rust (1.70)", "rust"),
])
def test_language_name(raw, expected):
    assert language_name(raw) == expected


def test_non_supported_language():
    with pytest.raises(ValueError):
        language_name("Perl (v5.18.2)")


def test_filter_handles_mixed_c_compilers(monkeypatch):
    monkeypatch.setitem(sys.modules, "tree_sitter", types.ModuleType("tree_sitter"))
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", types.ModuleType("tree_sitter_language_pack"))
    calls = []
    monkeypatch.setattr(sample_filter, "parser_for", lambda name: calls.append(name) or object())

    def s(user, lang):
        return Sample("abc001", user, user, 1000, Path("unused"), language=lang)

    groups = {"train": [s("gcc", "C (GCC 9.2)"), s("clang", "C (Clang 3.8.0)"),
                        s("perl", "Perl (v5.18.2)")], "valid": [], "test": []}
    selected, report = sample_filter.select_samples(groups, {"features": "ast_statistics", "languages": ["c"]})
    assert [x.user for x in selected["train"]] == ["gcc", "clang"]
    assert calls == ["c"]  # Parser lookup once per canonical grammar.
    assert report["excluded"]["train"]["total"] == 1
    assert report["excluded"]["train"]["languages"] == {"perl": 1}


def test_filter_does_not_hide_unsupported_variant_in_cache(monkeypatch):
    monkeypatch.setitem(sys.modules, "tree_sitter", types.ModuleType("tree_sitter"))
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", types.ModuleType("tree_sitter_language_pack"))
    monkeypatch.setattr(sample_filter, "parser_for", lambda name: object())
    original = sample_filter.language_name

    def strict_lang(name):
        if name == "C (Clang 3.8.0)":
            raise ValueError("unsupported compiler variant")
        return original(name)

    monkeypatch.setattr(sample_filter, "language_name", strict_lang)
    samples = [Sample("abc", "a", "1", 1000, Path("unused"), language="C (GCC 9.2)"),
               Sample("abc", "b", "2", 1000, Path("unused"), language="C (Clang 3.8.0)")]
    selected, report = sample_filter.select_samples({"train": samples}, {"features": "ast_statistics"})
    assert len(selected["train"]) == 1
    assert report["excluded"]["train"]["total"] == 1
