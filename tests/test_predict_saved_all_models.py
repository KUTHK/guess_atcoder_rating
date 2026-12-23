"""Check that classical-model scatter data can be recreated without refitting."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from src.predict_saved import predict_saved
from test_pipeline import sample_project


@pytest.mark.parametrize("name,model", [
    ("mean_baseline", "mean"),
    ("linear_tfidf", "linear"),
    ("forest_tfidf", "random_forest"),
])
def test_recover_predictions(sample_project, name, model):
    root = sample_project
    cfg = root / "configs/experiments.yaml"
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n  - name: forest_tfidf\n    model: random_forest\n    features: tfidf\n", encoding="utf-8")
    project = Path(__file__).resolve().parents[1]
    for cmd in ("manifest", "split", "train"):
        args = [sys.executable, "-m", "src.run", cmd, "--config", str(cfg)]
        if cmd == "train":
            args.extend(("--experiment", name))
        subprocess.run(args, check=True, cwd=project, capture_output=True, text=True)
    from src.plot_results import newest_run
    run = newest_run(root / "outputs", name, for_prediction=True)
    assert run.relative_to(root / "outputs").parts[3:5] == (model, "native")
    original = list(csv.DictReader((run / "predictions.csv").open(encoding="utf-8")))
    (run / "predictions.csv").unlink()
    (run / "rating_scatter.png").unlink()
    assert predict_saved(run, data_dir=root / "data") == run / "predictions.csv"
    recovered = list(csv.DictReader((run / "predictions.csv").open(encoding="utf-8")))
    assert [(r["sample_id"], r["user_id"], r["label_value"]) for r in original] == [
        (r["sample_id"], r["user_id"], r["label_value"]) for r in recovered]
    assert [float(r["pred"]) for r in recovered] == pytest.approx(
        [float(r["pred"]) for r in original], abs=1e-9)
    assert (run / "rating_scatter.png").exists()
    assert predict_saved(run, data_dir=root / "data") == run / "predictions.csv"
