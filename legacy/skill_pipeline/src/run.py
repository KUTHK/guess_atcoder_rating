"""Simple CLI: prepare data, run reproducible experiments, compare results."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import yaml

from src.common import manifest, splits
from src.common.ast import language_name
from src.common.dataset import load_samples
from src.common.metrics import save_results


def digest(path):
    """Fingerprint of the exact dataset / split used in an experiment."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unique(path):
    """Choose a new filename, never overwrite existing manifests, splits or runs."""
    path = Path(path)
    if not path.exists():
        return path
    for number in range(2, 10000):
        other = path.with_name(f"{path.stem}_{number:03d}{path.suffix}")
        if not other.exists():
            return other
    raise FileExistsError(f"No unused filename for {path}")


def latest(artifacts, kind, fallback):
    pointer = artifacts / f"latest_{kind}.txt"
    if not pointer.exists():
        return fallback
    saved = Path(pointer.read_text(encoding="utf-8").strip())
    return saved if saved.is_absolute() else artifacts / saved


def remember(artifacts, kind, path):
    path = Path(path).resolve()
    try:
        stored = path.relative_to(artifacts.resolve())
    except ValueError:
        stored = path
    (artifacts / f"latest_{kind}.txt").write_text(str(stored), encoding="utf-8")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def train_experiments(args, cfg, training, data, artifacts, outputs):
    split_path = Path(args.split_file) if args.split_file else latest(
        artifacts, "split", artifacts / "splits.json")
    group = splits.load(split_path)
    # A split always references the exact manifest used to create it.
    manifest_default = artifacts / group.get(
        "manifest_file", latest(artifacts, "manifest", artifacts / "manifest.jsonl").name)
    if group.get("manifest_path"):
        manifest_default = Path(group["manifest_path"])
    index = Path(args.manifest) if args.manifest else manifest_default
    index = index.resolve()
    if group.get("manifest_sha256") and digest(index) != group["manifest_sha256"]:
        raise ValueError("Split was generated from a different manifest. Run 'split' again.")
    if not index.is_file():
        raise FileNotFoundError(index)

    samples = {k: load_samples(index, data, group[k]) for k in ("train", "valid", "test")}
    languages = set(cfg.get("languages", []))
    if languages:
        def selected(sample):
            try:
                return language_name(sample.detected_language()) in languages
            except ValueError:
                return False
        samples = {k: [sample for sample in v if selected(sample)]
                   for k, v in samples.items()}
    counts = {k: len(v) for k, v in samples.items()}
    print("Samples:", counts)
    if any(n == 0 for n in counts.values()):
        raise ValueError("Empty dataset split; check manifest, split and language settings")

    experiments = [e for e in cfg["experiments"]
                   if not args.experiment or e["name"] == args.experiment]
    if not experiments:
        raise ValueError(f"Unknown experiment: {args.experiment}")
    contest_ids = [item["c"] for item in manifest.contests(index)]

    for exp in experiments:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", exp["name"]):
            raise ValueError("Experiment name must be a simple directory name")
        model = exp["model"]
        # Inheritance: global defaults -> model defaults -> experiment -> its training override.
        defaults = {k: v for k, v in training.items() if not isinstance(v, dict)}
        setting = {**defaults, **training.get(model, {}), **exp,
                   **exp.get("training", {})}
        setting["seed"] = int(setting.get("seed", 42))
        random.seed(setting["seed"])
        np.random.seed(setting["seed"])

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        output = unique(outputs / exp["name"] / run_id)
        output.mkdir(parents=True, exist_ok=False)
        snapshot = {"experiment": exp, "training": setting, "data_filter": {
            "languages": sorted(languages), "rated_only": cfg.get("rated_only", True)}}
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
        info = {"status": "running", "started_utc": timestamp(), "run_id": output.name,
                "experiment": exp["name"], "model": model,
                "contests": contest_ids, "contest_count": len(contest_ids),
                "manifest": str(index), "manifest_sha256": digest(index),
                "split_file": str(split_path.resolve()), "split_sha256": digest(split_path),
                "split_seed": group.get("seed"), "training_seed": setting["seed"],
                "samples": counts, "training_config": setting}
        path_info = output / "run_info.json"
        path_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        start = time.perf_counter()
        print(f"Running {exp['name']} -> {output}", flush=True)
        try:
            module = importlib.import_module(f"src.models.{model}.train")
            predictions, valid_metrics = module.fit_predict(
                samples["train"], samples["valid"], samples["test"], setting, output)
            report = save_results(output, samples["test"], predictions, valid_metrics, setting)
            info.update(status="completed", test_metrics=report["test"])
            print("Test:", json.dumps(report["test"], ensure_ascii=False), flush=True)
        except Exception as exc:
            info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            info.update(finished_utc=timestamp(), elapsed_seconds=round(time.perf_counter() - start, 2))
            path_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def compare(outputs):
    rows = []
    for report_path in sorted(outputs.rglob("metrics.json")):
        result = json.loads(report_path.read_text(encoding="utf-8"))
        run_info = report_path.parent / "run_info.json"
        detail = json.loads(run_info.read_text(encoding="utf-8")) if run_info.exists() else {}
        rows.append({"experiment": detail.get("experiment", report_path.parent.name),
                     "run": detail.get("run_id", "legacy"), **result["test"]})
    if not rows:
        raise FileNotFoundError("No metrics.json found; run train first")
    output = outputs / "comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(
            "experiment", "run", "mae", "rmse", "spearman", "color_accuracy", "samples"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison: {output}")
    for row in sorted(rows, key=lambda r: r["mae"]):
        print(row)


def main():
    parser = argparse.ArgumentParser(description="AtCoder programming-skill estimation")
    parser.add_argument("command", choices=("manifest", "split", "train", "compare", "plot"))
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--training-config", help="Training hyperparameters (default: configs/training.yaml)")
    parser.add_argument("--experiment", help="Experiment name (train/plot); omit to train all")
    parser.add_argument("--contests", "--contest", nargs="+", metavar="ID")
    parser.add_argument("--manifest", help="Manifest input for split/train or output path for manifest")
    parser.add_argument("--split-file", help="Split file to use for train")
    parser.add_argument("--run-dir", help="Specific result directory for plot")
    parser.add_argument("--save", action="store_true", help="Also save plotted figures as PNG")
    parser.add_argument("--no-show", action="store_true", help="Generate figures without GUI windows")
    args = parser.parse_args()
    if args.contests is not None and args.command != "manifest":
        parser.error("--contests can only be used with the manifest command")

    path = Path(args.config).resolve()
    cfg = read_yaml(path)
    base = path.parent.parent
    data = base / cfg.get("data_dir", "data")
    artifacts = base / cfg.get("artifacts_dir", "artifacts")
    outputs = base / cfg.get("outputs_dir", "outputs")
    artifacts.mkdir(parents=True, exist_ok=True)

    if args.command == "manifest":
        selected = args.contests if args.contests is not None else cfg.get("contests")
        if isinstance(selected, str):
            selected = [selected]
        target = unique(Path(args.manifest) if args.manifest else artifacts / "manifest.jsonl")
        result = manifest.build(data, target,
                                full_metadata=cfg.get("full_submission_metadata", False),
                                rated_only=cfg.get("rated_only", True), contest_ids=selected)
        remember(artifacts, "manifest", target)
        print("Manifest:", target, result)
    elif args.command == "split":
        index = Path(args.manifest) if args.manifest else latest(
            artifacts, "manifest", artifacts / "manifest.jsonl")
        conf = cfg.get("split", {})
        seed = conf.get("seed", 42)
        target = unique(artifacts / "splits" / f"{index.stem}_seed{seed}.json")
        result = splits.build(index, target, seed=seed,
                              train=conf.get("train", 0.8), valid=conf.get("valid", 0.1))
        remember(artifacts, "split", target)
        print("Split:", target, result)
    elif args.command == "train":
        train_path = Path(args.training_config) if args.training_config else base / "configs/training.yaml"
        training = read_yaml(train_path) if train_path.exists() else {}
        train_experiments(args, cfg, training, data, artifacts, outputs)
    elif args.command == "plot":
        from src.plot_results import newest_run, plot_run
        if not args.run_dir and not args.experiment:
            parser.error("plot requires --experiment or --run-dir")
        target = Path(args.run_dir) if args.run_dir else newest_run(outputs, args.experiment)
        print(f"Plotting: {target}")
        plot_run(target, save=args.save, show=not args.no_show)
    else:
        compare(outputs)


if __name__ == "__main__":
    main()
