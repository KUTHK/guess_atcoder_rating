"""Fixed-epoch, paired model comparisons on 100 AtCoder contests.

Run from the project root:
    python -m src.halfday --config configs/halfday.yaml --dry-run
    python -m src.halfday --config configs/halfday.yaml

One exact sampled train/valid/test set is shared by every model in a dataset.
Different language datasets may have different samples and sample counts.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import heapq
import importlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import yaml

from src.common.ast import language_name, parser_for
from src.common.data_location import resolve_data_dir
from src.common.dataset import Sample
from src.common.manifest import contests
from src.common.metrics import save_results
from src.common.sample_filter import language_id, parser_failure_reason, sample_fingerprints
from src.common.splits import load as load_split
from src.run import digest, latest, unique

SPLITS = ("train", "valid", "test")
TRANSFORMERS = {"bert", "codebert"}


def config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def sample_stream(index, data_dir, user_to_split):
    """Read manifest once, yielding lightweight references without opening code files."""
    for item in contests(index):
        contest = item["c"]
        for user, (rating, submissions) in item["u"].items():
            split = user_to_split.get(user)
            if split is None:
                continue
            for sub in submissions:
                sid = str(sub[0]) if isinstance(sub, list) else str(sub)
                problem = item.get("p", [])[sub[1]] if isinstance(sub, list) else ""
                language = item.get("l", [])[sub[2]] if isinstance(sub, list) else ""
                sample = Sample(contest, user, sid, rating,
                                data_dir / contest / user / f"{sid}.txt", problem, language)
                yield split, sample


def sample_priority(sample_id, seed):
    """Stable pseudo-random ordering, independent of manifest traversal order."""
    key = f"{seed}:{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def candidate_pools(index, data_dir, users, datasets, seed):
    """Bound memory & metadata reads: only the smallest-hash candidates survive."""
    memberships = {}
    for split in SPLITS:
        for user in users[split]:
            if user in memberships:
                raise ValueError(f"User present in multiple splits: {user}")
            memberships[user] = split
    heaps = {}
    for name, spec in datasets.items():
        factor = int(spec.get("candidate_factor", 8))
        if factor < 1:
            raise ValueError("candidate_factor must be >= 1")
        for split in SPLITS:
            cap = int(spec["caps"][split])
            if cap < 1:
                raise ValueError(f"{name}: caps.{split} must be positive")
            heaps[name, split] = (cap * factor, [])
    counter = 0
    for split, sample in sample_stream(index, data_dir, memberships):
        counter += 1
        score = sample_priority(sample.sample_id, seed)
        for name in datasets:
            limit, heap = heaps[name, split]
            entry = (-score, -counter, sample)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, entry)
    return {
        (name, split): [entry[2] for entry in sorted(heap, reverse=True)]
        for (name, split), (_, heap) in heaps.items()
    }


def select_dataset(name, spec, pools):
    """Fix the selected samples ONCE for all models in this language condition."""
    languages = {language_id(s) for s in spec.get("languages", [])}
    require_ast = bool(spec.get("require_ast", False))
    support = {}
    selected = {}
    counters = {"language": 0, "unsupported_ast": 0, "parser_unavailable": 0,
                "missing_language_metadata": 0}
    missing_examples = []
    for split in SPLITS:
        accepted = []
        for sample in pools[name, split]:
            # Avoid reading the submission metadata when no filter is required.
            if languages or require_ast:
                # The compact manifest usually omits language labels, so the
                # corresponding submission .json must exist on disk.  If it is
                # missing, do NOT misreport the problem as unsupported AST.
                metadata_path = sample.path.with_suffix(".json")
                if not sample.language and not metadata_path.is_file():
                    counters["missing_language_metadata"] += 1
                    if len(missing_examples) < 3:
                        missing_examples.append(str(metadata_path))
                    continue
                raw = sample.detected_language()
                if not raw.strip():
                    counters["missing_language_metadata"] += 1
                    if len(missing_examples) < 3:
                        missing_examples.append(str(metadata_path))
                    continue
                lang = language_id(raw)
                if languages and lang not in languages:
                    counters["language"] += 1
                    continue
                if require_ast:
                    try:
                        canonical = language_name(raw)
                    except ValueError:
                        counters["unsupported_ast"] += 1
                        continue
                    if canonical not in support:
                        try:
                            parser_for(canonical)
                            support[canonical] = "ok"
                        except ImportError as exc:
                            raise RuntimeError("Install AST extras: pip install -r requirements-ast.txt") from exc
                        except Exception as exc:
                            reason = parser_failure_reason(exc)
                            if reason is None:
                                raise
                            support[canonical] = reason
                    if support[canonical] != "ok":
                        counters["parser_unavailable"] += 1
                        continue
            accepted.append(sample)
            if len(accepted) == spec["caps"][split]:
                break
        selected[split] = accepted
    if missing_examples:
        counters["missing_examples"] = missing_examples
    return selected, counters


def write_selection(path, groups):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({split: [s.sample_id for s in groups[split]]
                                for split in SPLITS}, ensure_ascii=False, indent=2), encoding="utf-8")


def schedule(experiments, dataset_name):
    return [m for m in experiments if not m.get("datasets") or dataset_name in m["datasets"]]


def estimate_seconds(model, counts, settings, budget):
    """Planning estimate; active training is NEVER cut short by a time budget."""
    if model not in TRANSFORMERS:
        return 0.0
    batch = int(settings.get("batch_size", 8))
    epochs = int(settings["epochs"])
    if batch < 1 or epochs < 1:
        raise ValueError("batch_size and epochs must be positive")
    steps = math.ceil(counts["train"] / batch) * epochs
    return (steps * float(budget.get("measured_seconds_per_batch", 1267 / 2608))
            * float(budget.get("safety_factor", 1.6))
            + epochs * float(budget.get("validation_seconds_per_epoch", 45))
            + float(budget.get("setup_seconds_per_transformer", 300)))


def choose_epochs(prepared, cfg, experiments=None):
    """Pick one fixed 10-25 epoch count for ALL neural models before training."""
    schedule_cfg = cfg.get("schedule", {})
    min_epochs = int(schedule_cfg.get("min_epochs", 10))
    target_epochs = int(schedule_cfg.get("target_epochs", 25))
    if not 1 <= min_epochs <= target_epochs:
        raise ValueError("Expected 1 <= min_epochs <= target_epochs")
    budget = cfg.get("budget", {})
    hours = float(budget.get("hours", 12))
    fixed_allowance = (float(budget.get("reserve_minutes", 40))
                       + float(budget.get("other_models_minutes", 90))) * 60
    selected_models = experiments if experiments is not None else cfg["models"]
    transformer_runs = [
        (e, counts)
        for dataset_name, _, _, counts, _, _ in prepared
        for e in schedule(selected_models, dataset_name)
        if e["model"] in TRANSFORMERS
    ]
    # NOTE: Explicit dataset/model choices are already known before selecting epochs.
    def total_for(epochs):
        return sum(estimate_seconds(e["model"], counts,
                    {**cfg.get("training", {}).get(e["model"], {}), "epochs": epochs}, budget)
                   for e, counts in transformer_runs) + fixed_allowance
    if not transformer_runs:
        return target_epochs, fixed_allowance, hours * 3600
    if not schedule_cfg.get("auto_select_epochs", True):
        return target_epochs, total_for(target_epochs), hours * 3600
    for epochs in range(target_epochs, min_epochs - 1, -1):
        estimated = total_for(epochs)
        if estimated <= hours * 3600:
            return epochs, estimated, hours * 3600
    minimum = total_for(min_epochs)
    raise ValueError(f"Even {min_epochs} epochs are estimated to take "
                     f"{minimum/3600:.1f} h for the selected experiments "
                     f"(budget: {hours:.1f} h). Reduce datasets.mixed_ast.caps.train "
                     "or increase budget.hours; no training has been started.")


def run_one(*, output, dataset_name, groups, selection_file, manifest_path, split_path,
            dataset_id, exp, settings, contests_used, split_seed, caps):
    """A run has the same outputs as src.run train/compare/plot."""
    model_name = exp["model"]
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"{dataset_name}__{exp['name']}"
    result_dir = output / run_name / run_id
    result_dir.mkdir(parents=True, exist_ok=False)
    trial = {**settings, **exp, **exp.get("training", {})}
    trial["seed"] = int(trial.get("seed", 42))
    trial.pop("_stop_by_monotonic", None)
    trial.pop("patience", None)
    trial["early_stopping"] = False
    random.seed(trial["seed"])
    np.random.seed(trial["seed"])
    selected = sample_fingerprints(groups)
    info = {
        "status": "running", "experiment": run_name, "run_id": run_id,
        "dataset_name": dataset_name, "dataset_id": dataset_id,
        "model": model_name, "contests": contests_used, "contest_count": len(contests_used),
        "caps": caps, "split_seed": split_seed,
        "model_pretrained": trial.get("pretrained"), "manifest": str(manifest_path.resolve()),
        "manifest_sha256": digest(manifest_path),
        "split_file": str(split_path.resolve()), "split_sha256": digest(split_path),
        "sample_ids_file": str(selection_file.resolve()),
        "sample_fingerprints": selected,
        "samples": {split: len(groups[split]) for split in SPLITS},
        "training_seed": trial["seed"],
        "training_config": trial,
        "started_utc": now.isoformat(timespec="seconds")
    }
    snapshot = {"experiment": exp, "training": trial, "dataset": dataset_name,
                "selection_file": str(selection_file.resolve())}
    (result_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False), encoding="utf-8")
    info_file = result_dir / "run_info.json"
    info_file.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    start = time.monotonic()
    print(f"RUN {run_name} -> {result_dir}", flush=True)
    try:
        module = importlib.import_module(f"src.models.{model_name}.train")
        preds, valid_metrics = module.fit_predict(
            groups["train"], groups["valid"], groups["test"], trial, result_dir)
        report = save_results(result_dir, groups["test"], preds, valid_metrics, trial)
        info.update(status="completed", test_metrics=report["test"])
        print(f"DONE {run_name}: MAE={report['test']['mae']:.2f}", flush=True)
    except Exception as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        info.update(finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    elapsed_seconds=round(time.monotonic() - start, 1))
        info_file.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return result_dir


def write_summary(file, runs):
    file = Path(file)
    columns = ("dataset", "experiment", "dataset_id", "train", "valid", "test", "mae",
               "rmse", "spearman", "color_accuracy", "elapsed_seconds", "run_dir")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for run_dir in runs:
            info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
            if info.get("status") != "completed":
                continue
            scores = info["test_metrics"]
            writer.writerow({"dataset": info["dataset_name"],
                             "experiment": info["experiment"],
                             "dataset_id": info["dataset_id"],
                             "train": info["samples"]["train"],
                             "valid": info["samples"]["valid"],
                             "test": info["samples"]["test"],
                             "mae": scores["mae"], "rmse": scores["rmse"],
                             "spearman": scores["spearman"],
                             "color_accuracy": scores["color_accuracy"],
                             "elapsed_seconds": info["elapsed_seconds"],
                             "run_dir": str(run_dir)})
    print(f"Summary: {file}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fixed-epoch multi-model comparison (no early stopping)")
    ap.add_argument("--config", default="configs/halfday.yaml")
    ap.add_argument("--manifest", help="Override latest manifest (read only)")
    ap.add_argument("--split-file", help="Override latest user split (read only)")
    ap.add_argument("--data-dir", help="Directory containing source files and submission metadata")
    ap.add_argument("--datasets", nargs="+", help="Run only named datasets")
    ap.add_argument("--models", nargs="+", help="Run only named model specifications")
    ap.add_argument("--dry-run", action="store_true", help="Plan only; do not train")
    args = ap.parse_args(argv)
    spec_path = Path(args.config).resolve()
    root = spec_path.parent.parent
    cfg = config(spec_path)
    artifacts = root / cfg.get("artifacts_dir", "artifacts")
    output = root / cfg.get("outputs_dir", "outputs")
    data = resolve_data_dir(root, cfg, args.data_dir)
    manifest_path = Path(args.manifest).resolve() if args.manifest else latest(
        artifacts, "manifest", artifacts / "manifest.jsonl").resolve()
    split_path = Path(args.split_file).resolve() if args.split_file else latest(
        artifacts, "split", artifacts / "splits.json").resolve()
    if not manifest_path.exists() or not split_path.exists():
        raise FileNotFoundError("Create manifest and split first: python -m src.prepare_100")
    split = load_split(split_path)
    manifest_digest = digest(manifest_path)
    if manifest_digest != split.get("manifest_sha256"):
        raise ValueError("Split and manifest mismatch; regenerate the split")
    contests_used = [record["c"] for record in contests(manifest_path)]
    print(f"Manifest: {len(contests_used)} contests", flush=True)
    required_contests = int(cfg.get("required_contests", 100))
    if len(contests_used) != required_contests:
        raise ValueError(
            f"Manifest contains {len(contests_used)} contests; this experiment requires "
            f"{required_contests}. Create a {required_contests}-contest manifest and split with "
            "'python -m src.prepare_100 --config configs/halfday.yaml' after "
            "setting the correct data_dir. The existing manifest is unchanged."
        )
    if len(contests_used) != 100:
        print(f"NOTE: Manifest contains {len(contests_used)} contests.", flush=True)
    seed = int(cfg.get("selection_seed", 42))
    datasets = {key: val for key, val in cfg["datasets"].items()
                if not args.datasets or key in args.datasets}
    experiments = [e for e in cfg["models"]
                   if not args.models or e["name"] in args.models]
    if not datasets or not experiments:
        raise ValueError("No datasets/models selected. Check --datasets/--models.")

    print("Selecting paired subsets (manifest and split remain unchanged)...", flush=True)
    pools = candidate_pools(manifest_path, data, split, datasets, seed)
    prepared = []
    for dataset_name, ds_spec in datasets.items():
        groups, rejected = select_dataset(dataset_name, ds_spec, pools)
        counts = {k: len(v) for k, v in groups.items()}
        print(f"DATASET {dataset_name}: {counts} | rejected candidate samples: {rejected}", flush=True)
        if min(counts.values()) == 0:
            if rejected.get("missing_language_metadata"):
                raise FileNotFoundError(
                    f"Dataset {dataset_name} has an empty split: {counts}; "
                    f"{rejected['missing_language_metadata']} candidates lack submission "
                    "language metadata. Check data_dir and whether individual .json "
                    f"files are present. Examples: {rejected.get('missing_examples', [])}"
                )
            raise ValueError(f"Dataset {dataset_name} has an empty split: {counts}; "
                             "check the language labels, AST parsers, and sample caps")
        # Validate a common source-code dataset before starting any model.
        for split_name, samples in groups.items():
            for sample in samples:
                if not sample.path.is_file():
                    raise FileNotFoundError(
                        f"Selected {split_name} submission source is missing: {sample.path}. "
                        "Set data_dir to the directory containing the original .txt/.json files."
                    )
        ids = sample_fingerprints(groups)
        dataset_id = hashlib.sha256(json.dumps({
            "manifest": manifest_digest, "split": digest(split_path),
            "samples": ids}, sort_keys=True).encode()).hexdigest()
        # Persist the exact sample IDs during dry-run as well; all models will
        # reuse this one selection without touching the manifest.
        selection_file = artifacts / "halfday" / f"{dataset_name}_{dataset_id[:16]}.json"
        if not selection_file.exists():
            write_selection(selection_file, groups)
        else:
            stored = json.loads(selection_file.read_text(encoding="utf-8"))
            if any(stored.get(k) != [s.sample_id for s in groups[k]] for k in SPLITS):
                raise ValueError("Saved sample selection does not match current manifest/split")
        prepared.append((dataset_name, groups, rejected, counts, ds_spec, dataset_id))

    # Epoch selection is finalized ONCE, before training starts.  Nothing can
    # terminate training early based on validation metrics or elapsed time.
    epoch_count, estimated, hours = choose_epochs(prepared, cfg, experiments)
    print(f"PLAN: {epoch_count} fixed epochs for BERT / CodeBERT / AST-MLP; "
          "early stopping OFF", flush=True)
    print(f"PLAN: conservative total {estimated/3600:.2f} h "
          f"(target {hours/3600:.1f} h, not a guarantee)", flush=True)

    summary_path = unique(output / "halfday_comparison.csv")
    if args.dry_run:
        print("DRY RUN: training is not started.")
        return []

    runs, failures = [], []
    start = time.monotonic()
    for dataset_name, groups, rejected, counts, ds_spec, dataset_id in prepared:
        selection_file = artifacts / "halfday" / f"{dataset_name}_{dataset_id[:16]}.json"
        if not selection_file.exists():
            write_selection(selection_file, groups)
        else:
            stored = json.loads(selection_file.read_text(encoding="utf-8"))
            if any(stored.get(k) != [s.sample_id for s in groups[k]] for k in SPLITS):
                raise ValueError("Saved sample selection does not match current manifest/split")
        for exp in schedule(experiments, dataset_name):
            settings = {"seed": seed, **cfg.get("training", {}).get(exp["model"], {})}
            settings.update(exp.get("training", {}))
            if exp["model"] in TRANSFORMERS or exp["model"] == "ast_mlp":
                settings["epochs"] = epoch_count
            settings["early_stopping"] = False
            print(f"START {dataset_name}/{exp['name']} ", flush=True)
            try:
                run = run_one(output=output, dataset_name=dataset_name, groups=groups,
                              selection_file=selection_file, manifest_path=manifest_path,
                              split_path=split_path, dataset_id=dataset_id,
                              exp=exp, settings=settings, contests_used=contests_used,
                              split_seed=split.get("seed"), caps=ds_spec["caps"])
                runs.append(run)
                write_summary(summary_path, runs)
            except Exception as exc:
                failures.append(f"{dataset_name}/{exp['name']}: {exc}")
                print(f"FAILED {failures[-1]}", flush=True)
    if runs:
        write_summary(summary_path, runs)
    print(f"Elapsed wall time: {(time.monotonic() - start)/3600:.2f} h", flush=True)
    if failures:
        raise RuntimeError("Some experiments failed (completed runs are saved): "
                           + "; ".join(failures))
    return runs


if __name__ == "__main__":
    main()
