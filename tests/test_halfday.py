"""Offline smoke tests for bounded, model-matched half-day experiments."""
import csv
import json
from pathlib import Path

import yaml

from src.halfday import candidate_pools, main, sample_stream, select_dataset
from src.common.manifest import build
from src.common.splits import build as build_split


def setup_toy(tmp_path):
    root = tmp_path
    data = root / "data"
    contest = data / "abc001"
    contest.mkdir(parents=True)
    users = []
    for i in range(30):
        username = f"user{i:02d}"
        users.append({"UserScreenName": username, "Rating": 200 + 15 * i, "IsRated": True})
        folder = contest / username
        folder.mkdir()
        for j in range(2):
            (folder / f"{i * 2+j}.txt").write_text(f"x = {i}\nprint(x)\n", encoding="utf-8")
            (folder / f"{i * 2+j}.json").write_text(
                json.dumps({"language": "Python (3.8.2)"}), encoding="utf-8")
    (contest / "metadata.json").write_text(json.dumps({"results": users}), encoding="utf-8")
    artifacts = root / "artifacts"
    index = artifacts / "manifest.jsonl"
    build(data, index, contest_ids=["abc001"])
    split_path = artifacts / "splits.json"
    build_split(index, split_path, seed=42)
    return index, split_path


def make_cfg(root, name="toy"):
    (root / "configs").mkdir(exist_ok=True)
    cfg = {
        "data_dir": "data", "artifacts_dir": "artifacts", "outputs_dir": "outputs",
        "selection_seed": 42, "required_contests": 1,
        "budget": {"hours": 1, "reserve_minutes": 1},
        "datasets": {
            name: {"languages": ["python"], "require_ast": False,
                   "caps": {"train": 12, "valid": 3, "test": 3}, "candidate_factor": 3}},
        "training": {"linear": {"alpha": 1, "max_features": 100}, "mean": {}},
        "models": [
            {"name": "mean", "model": "mean", "features": "none", "preprocessing": []},
            {"name": "tfidf", "model": "linear", "features": "tfidf", "preprocessing": []}
        ]
    }
    out = root / "configs" / "halfday.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return out


def test_dataset_caps_and_repeatability(tmp_path):
    index, split_path = setup_toy(tmp_path)
    splits = json.loads(split_path.read_text())
    group = {"toy": {"languages": ["python"], "require_ast": False,
                     "caps": {"train": 10, "valid": 3, "test": 3}, "candidate_factor": 3}}
    p1 = candidate_pools(index, tmp_path / "data", splits, group, seed=42)
    p2 = candidate_pools(index, tmp_path / "data", splits, group, seed=42)
    a, _ = select_dataset("toy", group["toy"], p1)
    b, _ = select_dataset("toy", group["toy"], p2)
    for s in ("train", "valid", "test"):
        assert [x.sample_id for x in a[s]] == [x.sample_id for x in b[s]]
        assert len(a[s]) <= group["toy"]["caps"][s]
    assert len({x.user for x in a["train"]} & {x.user for x in a["test"]}) == 0


def test_dry_run_and_training_share_exact_dataset(tmp_path):
    index, split_path = setup_toy(tmp_path)
    conf = make_cfg(tmp_path)
    common = ["--config", str(conf), "--manifest", str(index), "--split-file", str(split_path)]
    main(common + ["--dry-run"])
    assert list((tmp_path / "artifacts" / "halfday").glob("toy_*.json"))
    runs = main(common)
    assert len(runs) == 2
    details = [json.loads((p / "run_info.json").read_text()) for p in runs]
    assert {x["dataset_id"] for x in details}.__len__() == 1
    assert all(x["status"] == "completed" for x in details)
    assert all((p / "rating_scatter.png").is_file() for p in runs)
    summary, = (tmp_path / "outputs").glob("comparisons/halfday/*/comparison.csv")
    with summary.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert len({r["dataset_id"] for r in rows}) == 1
