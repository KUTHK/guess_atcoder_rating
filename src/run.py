"""Simple CLI: prepare data, run reproducible experiments, compare results."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import random

import numpy as np
import yaml

from src.common import manifest, splits
from src.common.sample_filter import dataset_hash, select_samples, sample_fingerprints
from src.common.dataset import load_samples
from src.common.metrics import save_results
from src.common.run_layout import component, comparison_dir, make_run_dir, tracked_run
from src.experiment_index import read_json, regression_runs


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
    saved = Path(pointer.read_text(encoding="utf-8").strip().replace("\\", "/"))
    return saved if saved.is_absolute() else artifacts / saved


def remember(artifacts, kind, path):
    path = Path(path).resolve()
    try:
        stored = path.relative_to(artifacts.resolve())
    except ValueError:
        stored = path
    (artifacts / f"latest_{kind}.txt").write_text(str(stored), encoding="utf-8")


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def train_regression(outputs, samples, exp, setting, info, snapshot):
    """Use the same trainer and result contract in standalone and paired studies."""
    model = exp["model"]
    setting = dict(setting)
    setting.pop("training", None)
    setting["seed"] = int(setting.get("seed", 42))
    output, layout = make_run_dir(
        outputs, dataset_id=info["dataset_id"], experiment=setting, cfg=setting,
        label=info.get("dataset_name"))
    setting["loss"] = layout["loss_config"]
    snapshot = {**snapshot, "experiment": exp, "training": setting}
    info.update(layout, training_config=setting, training_seed=setting["seed"],
                samples={k: len(v) for k, v in samples.items()})
    with tracked_run(outputs, output, info, snapshot):
        random.seed(setting["seed"])
        np.random.seed(setting["seed"])
        print(f"Running {info['experiment']} -> {output}", flush=True)
        module = importlib.import_module(f"src.models.{model}.train")
        predictions, valid_metrics = module.fit_predict(
            samples["train"], samples["valid"], samples["test"], setting, output)
        report = save_results(output, samples["test"], predictions, valid_metrics, setting)
        info["test_metrics"] = report["test"]
        print("Test:", json.dumps(report["test"], ensure_ascii=False), flush=True)
    return output


def train_experiments(args, cfg, training, data, artifacts, outputs):
    split_path = Path(args.split_file) if args.split_file else latest(
        artifacts, "split", artifacts / "splits.json")
    group = splits.load(split_path)
    # A split always references the exact manifest used to create it.
    manifest_default = artifacts / group.get(
        "manifest_file", latest(artifacts, "manifest", artifacts / "manifest.jsonl").name)
    if group.get("manifest_path") and not manifest_default.is_file():
        manifest_default = Path(group["manifest_path"])
    index = Path(args.manifest) if args.manifest else manifest_default
    index = index.resolve()
    manifest_sha, split_sha = digest(index), digest(split_path)
    if group.get("manifest_sha256") and manifest_sha != group["manifest_sha256"]:
        raise ValueError("Split was generated from a different manifest. Run 'split' again.")
    if not index.is_file():
        raise FileNotFoundError(index)

    # Read the compact manifest once; language filtering is experiment-specific.
    all_samples = {k: load_samples(index, data, group[k])
                   for k in ("train", "valid", "test")}
    experiments = [e for e in cfg["experiments"]
                   if not args.experiment or e["name"] == args.experiment]
    if not experiments:
        raise ValueError(f"Unknown experiment: {args.experiment}")
    contest_ids = [item["c"] for item in manifest.contests(index)]

    for exp in experiments:
        samples, selection = select_samples(all_samples, exp, cfg.get("languages", []))
        counts = selection["after"]
        print(f"Samples for {exp['name']}: {counts}", flush=True)
        excluded_count = sum(x["total"] for x in selection["excluded"].values())
        if excluded_count:
            print(f"Excluded {excluded_count}: "
                  f"{json.dumps(selection['excluded'], ensure_ascii=False)}", flush=True)
        if any(n == 0 for n in counts.values()):
            raise ValueError(f"Empty split after filtering {exp['name']}: {counts}; "
                             "check languages and available AST parsers")
        fingerprints = sample_fingerprints(samples)
        # Different sample selections must never be presented as directly comparable.
        dataset_id = dataset_hash(manifest_sha, split_sha, fingerprints)
        component(exp["name"])
        model = exp["model"]
        defaults = {k: v for k, v in training.items() if not isinstance(v, dict) or k == "loss"}
        setting = {**defaults, **training.get(model, {}), **exp, **exp.get("training", {})}
        if getattr(args, "loss", None):
            setting["loss"] = {"name": args.loss}
            if args.delta is not None:
                setting["loss"]["delta"] = args.delta
        info = {"experiment": exp["name"], "dataset_name": cfg.get("dataset_name"),
                "contests": contest_ids, "contest_count": len(contest_ids),
                "manifest": str(index), "manifest_sha256": manifest_sha,
                "split_file": str(split_path.resolve()), "split_sha256": split_sha,
                "split_seed": group.get("seed"), "samples_before_filter": selection["before"],
                "sample_filter": selection, "sample_fingerprints": fingerprints,
                "dataset_id": dataset_id}
        snapshot = {"data_filter": {"languages": selection["requested_languages"],
                                    "ast_required": selection["ast_required"],
                                    "rated_only": cfg.get("rated_only", True)}}
        train_regression(outputs, samples, exp, setting, info, snapshot)


def compare(outputs):
    """Group completed regression results by dataset, never rank different tasks together."""
    rows = []
    for path, detail in regression_runs(outputs):
        if detail.get("status", "completed") != "completed":
            continue
        report = read_json(path / "metrics.json")
        if isinstance(report.get("metrics"), dict):
            report = report["metrics"]
        test = report.get("test", report.get("test_metrics", report))
        if not isinstance(test, dict) or not isinstance(test.get("mae"), (int, float)):
            continue
        selected = detail.get("sample_filter", {})
        row = {k: detail.get(k, "") for k in ("experiment", "model", "representation", "loss")}
        fp = detail.get("sample_fingerprints") or {}
        row.update(run=detail.get("run_id", path.name), dataset_id=detail.get("dataset_id") or "unknown",
                   valid_fingerprint=fp.get("valid"), test_fingerprint=fp.get("test"),
                   run_dir=path.relative_to(outputs).as_posix(),
                   excluded_samples=sum(x.get("total", 0) for x in selected.get("excluded", {}).values()))
        row.update({k: test.get(k) for k in ("mae", "rmse", "spearman", "color_accuracy", "samples")})
        rows.append(row)
    if not rows:
        raise FileNotFoundError("No completed regression metrics found; run train first")
    rows.sort(key=lambda row: (row["dataset_id"], row["experiment"], row["run"]))
    output = comparison_dir(outputs, "regression") / "comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison: {output}")
    ids = {row["dataset_id"] for row in rows}
    if len(ids) > 1 or "unknown" in ids:
        print("WARNING: Some runs use different or unverified datasets. "
              "Do not directly compare MAE/AC across different dataset_id values.")
    for row in rows:
        print(row)
    return output


def main():
    parser = argparse.ArgumentParser(description="AtCoder programming-skill estimation")
    parser.add_argument("command", choices=("manifest", "split", "train", "compare", "plot", "predict"))
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--training-config", help="Training hyperparameters (default: configs/training.yaml)")
    parser.add_argument("--experiment", help="Experiment name (train/plot/predict); omit to train all")
    parser.add_argument("--loss", choices=("mse", "mae", "huber"), help="Override one regression experiment")
    parser.add_argument("--delta", type=float, help="Huber threshold in standardized units")
    parser.add_argument("--contests", "--contest", nargs="+", metavar="ID")
    parser.add_argument("--manifest", help="Manifest input for split/train or output path for manifest")
    parser.add_argument("--split-file", help="Split file to use for train")
    parser.add_argument("--run-dir", help="Specific result directory for plot/predict")
    parser.add_argument("--save", action="store_true", help="Also save plotted figures as PNG")
    parser.add_argument("--no-show", action="store_true", help="Generate figures without GUI windows")
    args = parser.parse_args()
    if args.loss and (args.command != "train" or not args.experiment):
        parser.error("--loss requires train --experiment NAME")
    if args.delta is not None and args.loss != "huber":
        parser.error("--delta requires --loss huber")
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
    elif args.command == "predict":
        from src.plot_results import newest_run
        from src.predict_saved import predict_saved
        if not args.run_dir and not args.experiment:
            parser.error("predict requires --experiment or --run-dir")
        target = Path(args.run_dir) if args.run_dir else newest_run(outputs, args.experiment, for_prediction=True)
        print(f"Predicting from: {target}")
        predict_saved(target, data_dir=data)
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
