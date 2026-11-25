"""Regression tests for absent / relocated submission files.

No network or real model downloads are needed.
"""
import json
from pathlib import Path

import pytest
import yaml

from src.halfday import main as halfday_main
from src.prepare_100 import prepare


def toy_project(tmp_path, *, contests=2, require_ast=True):
    root = tmp_path / "project"
    data = tmp_path / "external" / "atcoder"
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True)
    for i in range(contests):
        contest = data / f"abc{100+i}"
        contest.mkdir(parents=True)
        rows = []
        for u in range(15):
            name = f"user{u:02d}"
            rows.append({"UserScreenName": name, "Rating": 200 + 10*u, "IsRated": True})
            folder = contest / name
            folder.mkdir(parents=True)
            sid = str(i*1000+u)
            (folder / f"{sid}.txt").write_text("print(1)\n", encoding="utf-8")
            (folder / f"{sid}.json").write_text(json.dumps({"language": "Python (3.8.2)"}))
        (contest / "metadata.json").write_text(json.dumps({"results": rows}))
    cfg = {
        "data_dir": "data", "artifacts_dir": "artifacts", "outputs_dir": "outputs",
        "required_contests": contests, "selection_seed": 42,
        "datasets": {"mixed_ast": {"languages": [], "require_ast": require_ast,
                                   "caps": {"train": 4, "valid": 1, "test": 1},
                                   "candidate_factor": 10}},
        "budget": {"hours": 1}, "schedule": {"min_epochs": 1, "target_epochs": 1},
        "training": {"mean": {}},
        "models": [{"name": "mean", "model": "mean", "features": "none", "preprocessing": []}]
    }
    cfg_path = cfg_dir / "halfday.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path, data


def test_prepare_external_data_dir_and_halfday_override(tmp_path):
    cfg, data = toy_project(tmp_path, require_ast=False)
    manifest, split = prepare(cfg, count=2, data_dir_override=str(data))
    assert manifest.is_file() and split.is_file()
    halfday_main(["--config", str(cfg), "--data-dir", str(data), "--dry-run"])
    assert list((cfg.parent.parent / "artifacts" / "halfday").glob("*.json"))


def test_missing_data_dir_reports_source_location_before_ast(tmp_path):
    cfg, data = toy_project(tmp_path)
    prepare(cfg, count=2, data_dir_override=str(data))
    with pytest.raises(FileNotFoundError, match="Data directory not found") as exc:
        halfday_main(["--config", str(cfg), "--dry-run"])
    assert "compact manifest" in str(exc.value)


def test_no_submission_metadata_is_not_misclassified_as_unsupported_ast(tmp_path):
    cfg, data = toy_project(tmp_path)
    prepare(cfg, count=2, data_dir_override=str(data))
    for path in data.glob("abc*/user*/*.json"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match="lack submission language metadata") as exc:
        halfday_main(["--config", str(cfg), "--data-dir", str(data), "--dry-run"])
    assert ".json" in str(exc.value)


def test_stale_manifest_is_rejected_before_filter(tmp_path):
    cfg, data = toy_project(tmp_path, contests=2)
    prepare(cfg, count=1, data_dir_override=str(data))
    with pytest.raises(ValueError, match="Manifest contains 1 contests"):
        halfday_main(["--config", str(cfg), "--data-dir", str(data), "--dry-run"])


def test_missing_source_is_reported_before_model_training(tmp_path):
    cfg, data = toy_project(tmp_path, require_ast=False)
    prepare(cfg, count=2, data_dir_override=str(data))
    for path in data.glob("abc*/user*/*.txt"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match="Selected .* submission source is missing"):
        halfday_main(["--config", str(cfg), "--data-dir", str(data), "--dry-run"])
