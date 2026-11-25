"""Confusion-style heatmaps can be regenerated without retraining models."""
import json

import numpy as np
import pandas as pd
import pytest

from src.cluster_matrix import (color_ids, counts_table, row_percent,
                                save_from_assignments, main)


def assignments():
    # k=8: arbitrary cluster numbering is deliberately not the true color number.
    mapping = [5, 2, 6, 0, 7, 1, 4, 3]
    rows = []
    for split in ("train", "valid", "test"):
        for color in range(8):
            for rep in range(4):
                cluster = mapping[color]
                if split == "test" and color == 3 and rep == 0:
                    cluster = mapping[1]  # One purposeful mistake.
                rows.append({"split": split, "k": 8, "cluster": cluster,
                             "rating": color * 400 + 120})
    for k in (4, 12):
        for split in ("train", "test"):
            for c in range(8):
                for rep in range(3):
                    rows.append({"split": split, "k": k,
                                 "cluster": (c + rep) % k,
                                 "rating": c * 400 + 100})
    return pd.DataFrame(rows)


def test_count_and_normalization():
    m = counts_table([0, 0, 1, 7], [2, 2, 0, 1], 3)
    assert m.shape == (8, 3)
    assert m[0, 2] == 2 and m[1, 0] == 1 and m[7, 1] == 1
    assert row_percent(m)[0, 2] == 100
    assert np.all(row_percent(m)[2] == 0)
    assert list(color_ids([0, 399, 400, 1200, 2800, 3400])) == [0, 0, 1, 3, 7, 7]


def test_auto_heatmaps_for_all_k(tmp_path):
    out = tmp_path / "ast"
    out.mkdir()
    assignments().to_csv(out / "assignments.csv", index=False)
    generated = save_from_assignments(out / "assignments.csv")
    for k in (4, 8, 12):
        assert (out / f"confusion_matrix_k{k}.png").stat().st_size > 5000
        matrix = pd.read_csv(out / f"cluster_color_counts_k{k}.csv")
        assert matrix.iloc[:, 1:].to_numpy().sum() == (32 if k == 8 else 24)
        assert (out / f"cluster_color_row_percent_k{k}.csv").is_file()
    assert "aligned_confusion_matrix_k8.png" in generated
    aligned = pd.read_csv(out / "aligned_confusion_matrix_k8.csv")
    assert np.trace(aligned.iloc[:, 1:].to_numpy()) == 31
    assert np.sum(aligned.iloc[:, 1:].to_numpy()) == 32
    metadata = json.loads((out / "aligned_confusion_matrix_k8_info.json").read_text())
    assert metadata["mapping_fitted_on"] == "train"
    assert metadata["test_accuracy"] == pytest.approx(31 / 32)
    remap = pd.read_csv(out / "cluster_to_color_k8.csv")
    assert sorted(remap["mapped_color_id"].tolist()) == list(range(8))


def test_existing_run_replot_without_raw_data(tmp_path, monkeypatch):
    project = tmp_path
    sample_dir = project / "outputs" / "clustering" / "20261114_120000" / "tfidf"
    sample_dir.mkdir(parents=True)
    assignments().to_csv(sample_dir / "assignments.csv", index=False)
    main(["--run-dir", str(sample_dir.parent), "--models", "tfidf", "--k", "8"])
    assert (sample_dir / "confusion_matrix_k8.png").is_file()
    assert not (sample_dir / "confusion_matrix_k4.png").exists()


def test_validate_columns(tmp_path):
    output = tmp_path / "assignments.csv"
    pd.DataFrame({"rating": [100], "cluster": [0]}).to_csv(output, index=False)
    with pytest.raises(ValueError, match="Missing assignment columns"):
        save_from_assignments(output)
