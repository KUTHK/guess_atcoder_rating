"""Regression tests for experiment-specific language filtering and AST fallback."""
import json
import sys
import types
from pathlib import Path

import pytest
from test_pipeline import sample_project

from src.common.dataset import Sample
from src.common.sample_filter import select_samples, sample_fingerprints


def make_groups():
    return {
        "train": [Sample("abc100", "alice", "101", 1200, Path("unused"), language="C++ 17 (GCC)"),
                  Sample("abc100", "bob", "102", 800, Path("unused"), language="Perl (v5.18.2)")],
        "valid": [Sample("abc100", "carol", "103", 600, Path("unused"), language="C++ 17 (GCC)")],
        "test": [Sample("abc100", "dan", "104", 400, Path("unused"), language="Python (3.11)")],
    }


def test_languages_per_experiment_overrides_global():
    groups = make_groups()
    all_rows, meta = select_samples(groups, {"features": "tfidf", "languages": []}, ["cpp"])
    assert {k: len(v) for k, v in all_rows.items()} == {"train": 2, "valid": 1, "test": 1}
    assert meta["requested_languages"] == []

    cpp_rows, meta = select_samples(groups, {"features": "tfidf"}, ["cpp"])
    assert {k: len(v) for k, v in cpp_rows.items()} == {"train": 1, "valid": 1, "test": 0}
    assert meta["excluded"]["train"]["languages"] == {"perl": 1}
    assert meta["excluded"]["test"]["languages"] == {"python": 1}

    perl_rows, _ = select_samples(groups, {"features": "tfidf", "languages": ["perl"]})
    assert len(perl_rows["train"]) == 1  # Unsupported AST language still works for TF-IDF.


def test_ast_skips_unsupported_languages_and_tracks_counts(monkeypatch):
    from src.common import sample_filter

    monkeypatch.setitem(sys.modules, "tree_sitter", types.ModuleType("tree_sitter"))
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", types.ModuleType("tree_sitter_language_pack"))

    def mock_parser(lang):
        if lang not in ("cpp", "python"):
            raise ValueError(f"unsupported: {lang}")
        return object()

    monkeypatch.setattr(sample_filter, "parser_for", mock_parser)
    groups = make_groups()
    selected, report = select_samples(groups, {"features": "ast_statistics"})
    assert [s.user for s in selected["train"]] == ["alice"]
    assert report["excluded"]["train"]["reasons"] == {"unsupported_ast_language": 1}
    assert report["excluded"]["train"]["languages"] == {"perl": 1}
    assert report["after"] == {"train": 1, "valid": 1, "test": 1}
    assert sample_fingerprints(selected) != sample_fingerprints(groups)


def test_ast_needed_for_source_transforms(monkeypatch):
    from src.common import sample_filter

    monkeypatch.setitem(sys.modules, "tree_sitter", types.ModuleType("tree_sitter"))
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", types.ModuleType("tree_sitter_language_pack"))
    monkeypatch.setattr(sample_filter, "parser_for", lambda lang: object()
                        if lang != "perl" else (_ for _ in ()).throw(ValueError("not supported")))
    _, report = select_samples(make_groups(), {"features": "code_tokens", "preprocessing": ["remove_comments"]})
    assert report["ast_required"] is True
    assert report["excluded"]["train"]["total"] == 1


def test_sample_fingerprint_independent_of_manifest_row_order():
    groups = make_groups()
    reversed_groups = {k: list(reversed(v)) for k, v in groups.items()}
    assert sample_fingerprints(groups) == sample_fingerprints(reversed_groups)


def test_filtered_training_and_prediction_replay(sample_project):
    """A language-filtered run must replay its exact sample IDs from saved settings."""
    import subprocess
    from src.predict_saved import predict_saved

    root = sample_project
    # One participant used Perl across two contests (4 submissions).
    for contest in ("abc100", "abc101"):
        for file in (root / "data" / contest / "user5").glob("*.json"):
            info = json.loads(file.read_text(encoding="utf-8"))
            info["language"] = "Perl (v5.18.2)"
            file.write_text(json.dumps(info), encoding="utf-8")
    config = root / "configs" / "experiments.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "    features: tfidf", "    features: tfidf\n    languages: [cpp]"), encoding="utf-8")
    project = Path(__file__).resolve().parents[1]
    for cmd in ("manifest", "split", "train"):
        args = [sys.executable, "-m", "src.run", cmd, "--config", str(config)]
        if cmd == "train":
            args += ["--experiment", "linear_tfidf"]
        subprocess.run(args, cwd=project, check=True, capture_output=True, text=True)
    run = next((root / "outputs" / "linear_tfidf").iterdir())
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    assert sum(s["total"] for s in info["sample_filter"]["excluded"].values()) == 4
    assert info["sample_filter"]["requested_languages"] == ["cpp"]
    assert info["dataset_id"]
    original = (run / "predictions.csv").read_bytes()
    (run / "predictions.csv").unlink()
    assert predict_saved(run, data_dir=root / "data").is_file()
    assert (run / "predictions.csv").read_bytes() == original


def test_compare_warns_about_different_datasets(tmp_path, capsys):
    from src.run import compare

    for name, dataset in (("a", "same-data"), ("b", "different-data")):
        root = tmp_path / name / "run"
        root.mkdir(parents=True)
        (root / "run_info.json").write_text(json.dumps({
            "experiment": name, "run_id": "run", "dataset_id": dataset}), encoding="utf-8")
        (root / "metrics.json").write_text(json.dumps({
            "test": {"mae": 10, "rmse": 15, "spearman": 0.8,
                     "color_accuracy": 30, "samples": 7}}), encoding="utf-8")
    compare(tmp_path)
    printed = capsys.readouterr().out
    assert "WARNING" in printed
    assert "Do not directly compare" in printed
    assert "dataset_id" in (tmp_path / "comparison.csv").read_text(encoding="utf-8")
