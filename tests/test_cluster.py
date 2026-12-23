"""No pretrained-model downloads needed for these tests."""
from pathlib import Path
import json

import numpy as np
import pytest

from src.cluster import fetch_records, fit_clusters, main, rating_color


def fixture_dataset(tmp_path):
    project = tmp_path
    (project / "configs").mkdir()
    (project / "outputs" / "mixed_ast__codebert_raw" / "one").mkdir(parents=True)
    data = project / "raw"
    rows = []
    selected = {"train": [], "valid": [], "test": []}
    for i in range(25):
        uid = f"user{i:03d}"
        sid = str(100 + i)
        contest = "abc100" if i < 18 else "abc101"
        txt = data / contest / uid / f"{sid}.txt"
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text(f"x = {i}\nprint(x * {i+1})\n", encoding="utf-8")
        txt.with_suffix(".json").write_text(json.dumps({"language": "Python (3.8)"}))
        split = "train" if i < 17 else "valid" if i < 21 else "test"
        selected[split].append(f"{contest}/{uid}/{sid}")
        rows.append((contest, uid, sid, 200 + 50 * i))
    manifest = project / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"version": 1}}) + "\n")
        for contest in ("abc100", "abc101"):
            users = {user: [rating, [sid]] for c, user, sid, rating in rows if c == contest}
            f.write(json.dumps({"c": contest, "u": users}) + "\n")
    chosen = project / "selection.json"
    chosen.write_text(json.dumps(selected), encoding="utf-8")
    run_info = project / "outputs" / "mixed_ast__codebert_raw" / "one" / "run_info.json"
    run_info.write_text(json.dumps({"status": "completed", "sample_ids_file": str(chosen),
                                    "manifest": str(manifest), "dataset_id": "fixed"}), encoding="utf-8")
    config = project / "configs" / "clustering.yaml"
    config.write_text("data_dir: raw\nclusters: [2, 3]\nsvd_components: 3\n", encoding="utf-8")
    return project, config, manifest, selected


def test_color_bands():
    assert [rating_color(x) for x in [0, 399, 400, 1199, 1200, 2800]] == [0, 0, 1, 2, 3, 7]


def test_fixed_selection_and_clustering_without_leakage(tmp_path):
    root, cfg, manifest, ids = fixture_dataset(tmp_path)
    groups = fetch_records(manifest, ids, root / "raw")
    assert all([r["rating"] for r in groups[s]] for s in ("train", "valid", "test"))
    # Numerical features for testing clustering logic, independent of Rating labels.
    data = {s: np.array([[i, (i*i)%7] for i in range(len(groups[s]))], dtype="float32")
            for s in ("train", "valid", "test")}
    km, assign, medians, silhouette, report = fit_clusters(data, groups, 2, 42)
    assert len(assign["test"]) == 4
    assert "cluster_median_mae" in report["test"]
    assert np.isfinite(report["test"]["ari_rating_color"])


def test_full_cli_tf_idf_only(tmp_path):
    root, cfg, manifest, ids = fixture_dataset(tmp_path)
    out = main(["--config", str(cfg), "--models", "tfidf"])
    assert (out / "comparison.csv").exists()
    comp = (out / "comparison.csv").read_text(encoding="utf-8-sig")
    assert "ari_rating_color" in comp
    from src.common.studies import study_path
    dest = study_path(out, "tfidf")
    assert dest.parts[-5:-1] == ("clustering", "tfidf", "kmeans", "native")
    assert (dest / "clusters_k2.png").is_file()
    assert (dest / "cluster_rating_k3.csv").is_file()
    assert (dest / "assignments.csv").is_file()
    assert not (out / "ast").exists()


def test_missing_selection_is_not_silently_rebuilt(tmp_path):
    root, cfg, manifest, ids = fixture_dataset(tmp_path)
    info = root / "outputs" / "mixed_ast__codebert_raw" / "one" / "run_info.json"
    broken = json.loads(info.read_text())
    broken["sample_ids_file"] = "does-not-exist.json"
    info.write_text(json.dumps(broken))
    with pytest.raises(FileNotFoundError, match="selection"):
        main(["--config", str(cfg), "--models", "tfidf"])


def test_user_aggregate_embeddings_without_rating_in_vectors():
    from src.cluster import aggregate_by_user
    records = {
        "train": [
            {"sample_id": "a", "user_id": "alice", "rating": 100,
             "language": "Python", "problem_id": "A"},
            {"sample_id": "b", "user_id": "alice", "rating": 500,
             "language": "Python", "problem_id": "B"},
            {"sample_id": "c", "user_id": "bob", "rating": 800,
             "language": "C++", "problem_id": "A"}],
        "valid": [{"sample_id": "d", "user_id": "carol", "rating": 1000,
                   "language": "Python", "problem_id": "A"}],
        "test": [{"sample_id": "e", "user_id": "dan", "rating": 1200,
                  "language": "Python", "problem_id": "A"}],
    }
    vectors = {"train": np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
               "valid": np.array([[7, 8]], dtype=np.float32),
               "test": np.array([[9, 10]], dtype=np.float32)}
    rows, xs = aggregate_by_user(records, vectors)
    assert len(rows["train"]) == 2
    assert rows["train"][0]["rating"] == 300
    assert rows["train"][0]["submission_count"] == 2
    assert np.allclose(xs["train"][0], [2, 3])
