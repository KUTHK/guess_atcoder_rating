"""Discover experiment runs and rebuild outputs/index.csv without moving them."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

FIELDS = (
    "run_id", "status", "dataset_id", "dataset_folder", "task", "representation",
    "model", "loss", "delta", "gamma", "experiment", "training_seed", "max_length",
    "train", "valid", "test", "train_fingerprint", "valid_fingerprint", "test_fingerprint",
    "valid_mae", "valid_macro_f1", "test_mae", "test_rmse", "test_spearman", "test_color_accuracy",
    "test_accuracy", "test_macro_f1", "elapsed_seconds", "started_utc", "git_commit", "run_dir",
)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def records(outputs):
    """Yield one record per run. Comparison folders are not individual runs."""
    for root, dirs, files in os.walk(outputs):
        path = Path(root)
        if path == Path(outputs) and "comparisons" in dirs:
            dirs.remove("comparisons")
        if "metadata.json" not in files and "run_info.json" not in files:
            continue
        info = read_json(path / "metadata.json") or read_json(path / "run_info.json")
        if info and ("status" in info or "training_status" in info or "metrics.json" in files):
            yield path, info
            if info.get("schema_version") == 1:
                dirs.clear()


def run_time(path, info):
    stamp = info.get("started_utc") or info.get("finished_utc") or path.name
    for fmt in (None, "%Y%m%d_%H%M%S_%f", "%Y%m%d_%H%M%S", "%Y%m%dT%H%M%S%fZ"):
        try:
            dt = (datetime.fromisoformat(stamp) if fmt is None else
                  datetime.strptime(stamp.split("Z_")[0] + "Z" if "Z_" in stamp else stamp, fmt))
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
        except (ValueError, TypeError, OverflowError):
            continue
    return path.stat().st_mtime


def regression_runs(outputs, experiment=None):
    """Search both layouts by metadata, most recent first."""
    matches = []
    for path, info in records(outputs):
        if info.get("task", "regression") != "regression":
            continue
        name = info.get("experiment")
        if not name and path.parent.parent == Path(outputs):
            name = path.parent.name
        if experiment is None or name == experiment:
            matches.append((path, info))
    return sorted(matches, key=lambda pair: run_time(*pair), reverse=True)


def collect(outputs: Path) -> list[dict]:
    rows = []
    for path, info in sorted(records(outputs)):
        metrics = read_json(path / "metrics.json")
        if isinstance(metrics.get("metrics"), dict):
            metrics = metrics["metrics"]
        valid = metrics.get("validation", metrics.get("valid_metrics"))
        valid = valid if isinstance(valid, dict) else {}
        test = metrics.get("test")
        if not isinstance(test, dict):
            test = metrics.get("test_metrics") or info.get("test_metrics") or metrics
        test = test if isinstance(test, dict) else {}
        counts = info.get("samples", info.get("sample_counts", info.get("counts")))
        counts = counts if isinstance(counts, dict) else {}
        hashes = info.get("sample_fingerprints")
        cfg = info.get("training_config")
        spec = info.get("loss_config")
        row = {key: info.get(key, "") for key in FIELDS}
        row.update(run_id=info.get("run_id", path.name),
                   status=info.get("status", info.get("training_status", "unknown")),
                   run_dir=path.relative_to(outputs).as_posix())
        for split in ("train", "valid", "test"):
            row[split] = counts.get(split, "")
            if isinstance(hashes, dict):
                row[split + "_fingerprint"] = hashes.get(split, "")
        for key in ("mae", "rmse", "spearman", "color_accuracy", "accuracy", "macro_f1"):
            row["test_" + key] = test.get(key, "")
        if "macro_f1_all8" in test:
            row["test_macro_f1"] = test["macro_f1_all8"]
        for key in ("mae", "macro_f1"):
            row["valid_" + key] = valid.get(key, metrics.get("valid_" + key, ""))
        if isinstance(cfg, dict):
            row["max_length"] = cfg.get("max_length", "")
        if isinstance(spec, dict):
            for key in ("delta", "gamma"):
                row[key] = spec.get(key, "")
        rows.append(row)
    return rows


def write_index(outputs: Path, destination: Path | None = None) -> Path:
    outputs = Path(outputs)
    destination = Path(destination) if destination else outputs / "index.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", delete=False,
                                dir=destination.parent)
    tmp = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(collect(outputs))
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args(argv)
    print(f"Experiment index: {write_index(args.outputs, args.dest)}")


if __name__ == "__main__":
    main()
