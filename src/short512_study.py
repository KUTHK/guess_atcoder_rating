"""C++ experiment on a *single* dataset accepted by four <=512 token checks.

Requires the existing src.language_size_study, src.halfday, model directories,
and the matching 100-contest manifest/user split. Does not modify old files.

Commands:
    python -m src.short512_study --prepare-only
    python -m src.short512_study --sizes 6000 --lengths 512
    python -m src.short512_study --sizes 20000 --lengths 256 512
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

from src.common.data_location import resolve_data_dir
from src.common.dataset import Sample
from src.common.sample_filter import language_id
from src.common.splits import load as load_split
from src.halfday import candidate_pools, run_one, write_selection, write_summary
from src.language_size_study import (
    cleanup_checkpoints, completed_run, dataset_identity,
    grouped_sizes, read_yaml, select_manifest_pair, verify_groups,
)
from src.common.run_layout import comparison_dir

SPLITS = ("train", "valid", "test")
EXPERIMENTS = ("bert_raw", "bert_ast_tokens", "codebert_raw", "codebert_ast_tokens")
CACHE_VERSION = 2


def make_experiments():
    return {
        "bert_raw": {"name": "bert_raw", "model": "bert", "features": "code_tokens", "preprocessing": []},
        "bert_ast_tokens": {"name": "bert_ast_tokens", "model": "bert", "features": "ast_tokens", "preprocessing": []},
        "codebert_raw": {"name": "codebert_raw", "model": "codebert", "features": "code_tokens", "preprocessing": []},
        "codebert_ast_tokens": {"name": "codebert_ast_tokens", "model": "codebert", "features": "ast_tokens", "preprocessing": []},
    }


def effective_config(cfg):
    """Validate *before* loading models/reading the 1.4M-submission manifest."""
    if (int(cfg.get("contest_first", 50)), int(cfg.get("contest_last", 149))) != (50, 149):
        raise ValueError("This study requires abc050..abc149 (100 contests)")
    caps = cfg.get("caps", {})
    sizes = sorted(set(map(int, cfg.get("train_sizes", (6000, 12000, 20000)))))
    if not sizes or min(sizes) <= 0 or int(caps.get("valid", 0)) <= 0 or int(caps.get("test", 0)) <= 0:
        raise ValueError("train_sizes and caps.valid/test must be positive")
    budget = int(cfg.get("token_limit", 512))
    if budget != 512:
        raise ValueError("Selection is fixed to <=512 tokens in all four representations")
    factor = int(cfg.get("candidate_factor", 12))
    if factor <= 0:
        raise ValueError("candidate_factor must be positive")
    training = cfg.get("training", {})
    for name in ("bert", "codebert"):
        if not training.get(name, {}).get("pretrained"):
            raise ValueError(f"Missing training.{name}.pretrained")
    return sizes


def source_key(sample):
    return f"{sample.contest}/{sample.user}/{sample.submission}"


def pack_sample(split, sample):
    # Do NOT call detected_language() on every sample: expensive filesystem I/O.
    return [split, sample.contest, sample.user, str(sample.submission),
            sample.rating, sample.problem, sample.language]


def unpack_sample(row, data_dir):
    split, contest, user, submission, rating, problem, lang = row
    sample = Sample(contest, user, submission, float(rating),
                    data_dir / contest / user / f"{submission}.txt", problem, lang)
    return split, sample


def candidate_cache(artifacts, manifest_sha, split_sha, cfg):
    selection = [CACHE_VERSION, manifest_sha, split_sha, "cpp", cfg.get("selection_seed", 42),
                 max(cfg.get("train_sizes", [20000])), int(cfg["caps"]["valid"]),
                 int(cfg["caps"]["test"]), int(cfg["candidate_factor"])]
    key = hashlib.sha256(json.dumps(selection).encode()).hexdigest()[:18]
    return artifacts / "short512_study" / f"cpp_candidates_{key}.jsonl.gz"


def load_candidates_or_build(manifest, data_dir, split, artifacts, cfg, msha, ssha):
    """Manifest is scanned ONCE for a fixed selection config; reuse gzip afterwards."""
    path = candidate_cache(artifacts, msha, ssha, cfg)
    if path.is_file():
        print(f"REUSE CANDIDATES: {path}", flush=True)
        result = {k: [] for k in SPLITS}
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                split_name, sample = unpack_sample(json.loads(line), data_dir)
                result[split_name].append(sample)
        return result
    print("Selecting candidate submission IDs from the EXISTING manifest (first run)...", flush=True)
    pools = candidate_pools(
        manifest, data_dir, split,
        {"cpp": {"caps": {"train": max(cfg["train_sizes"]),
                           "valid": int(cfg["caps"]["valid"]),
                           "test": int(cfg["caps"]["test"])},
                 "candidate_factor": int(cfg["candidate_factor"])}},
        int(cfg.get("selection_seed", 42)),
    )
    result = {name: pools["cpp", name] for name in SPLITS}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as file:
        for name in SPLITS:
            for sample in result[name]:
                file.write(json.dumps(pack_sample(name, sample), ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"CANDIDATES CACHED: {path} | ",
          {name: len(result[name]) for name in SPLITS}, flush=True)
    return result


class DecisionCache:
    """Commit short-token verdicts incrementally; interrupted scans can resume."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.execute("""CREATE TABLE IF NOT EXISTS checks (
            sample TEXT PRIMARY KEY,
            reason TEXT NOT NULL,
            lengths TEXT NOT NULL
        )""")
        self.db.commit()
        self.pending = 0

    def get(self, key):
        row = self.db.execute("SELECT reason, lengths FROM checks WHERE sample=?", (key,)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def set(self, key, reason, lengths):
        self.db.execute("INSERT OR REPLACE INTO checks VALUES (?,?,?)",
                        (key, reason, json.dumps(lengths, separators=(",", ":"))))
        self.pending += 1
        if self.pending >= 200:
            self.flush()

    def flush(self):
        self.db.commit()
        self.pending = 0

    def close(self):
        self.flush()
        self.db.close()


class FourWayLengthChecker:
    """Same preprocessing path and tokenizer settings as transformer training."""

    def __init__(self, training, token_limit=512):
        from transformers import AutoTokenizer
        self.limit = token_limit
        self.models = {
            name: AutoTokenizer.from_pretrained(training[name]["pretrained"], use_fast=True)
            for name in ("bert", "codebert")
        }
        self.experiments = make_experiments()
        # src.common.preprocess.represent reads Sample.source(), Tree-sitter AST, etc.
        from src.common.preprocess import represent
        self.represent = represent

    def count_at_most_limit_plus_one(self, model, text):
        # max_length=513 returns EXACT length for every passing code (<=512).
        # Rejected codes are 513; no giant token ID list is allocated.
        result = self.models[model](
            text, truncation=True, max_length=self.limit + 1,
            add_special_tokens=True, return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(result["input_ids"])

    def check(self, sample):
        """Return (reason, lengths). All four representations must fit."""
        try:
            lang = sample.detected_language()
            if not lang or not lang.strip():
                return "missing_language_metadata", {}
            if language_id(lang) != "cpp":
                return "not_cpp", {}
            if not sample.path.is_file():
                raise FileNotFoundError(f"Missing source file: {sample.path}")
            raw = self.represent(sample, self.experiments["bert_raw"])
            lengths = {}
            for model in ("bert", "codebert"):
                count = self.count_at_most_limit_plus_one(model, raw)
                lengths[f"{model}_raw"] = count
                if count > self.limit:
                    return f"over512_{model}_raw", lengths
            ast_text = self.represent(sample, self.experiments["bert_ast_tokens"])
            if not ast_text.strip():
                return "empty_ast", lengths
            for model in ("bert", "codebert"):
                count = self.count_at_most_limit_plus_one(model, ast_text)
                lengths[f"{model}_ast"] = count
                if count > self.limit:
                    return f"over512_{model}_ast", lengths
            return "ok", lengths
        except (UnicodeDecodeError, OSError) as ex:
            # Missing data should not be silently replaced by a smaller dataset.
            raise RuntimeError(f"Cannot read {sample.path}: {ex}") from ex


def selected_dataset(candidates, cache, checker, caps):
    """Deterministic order, independent per split; one shared dataset for four models."""
    accepted = {split: [] for split in SPLITS}
    counters = {split: Counter() for split in SPLITS}
    try:
        for split in SPLITS:
            for i, sample in enumerate(candidates[split], 1):
                if len(accepted[split]) >= int(caps[split]):
                    break
                key = source_key(sample)
                cached = cache.get(key)
                if cached:
                    reason, lengths = cached
                else:
                    reason, lengths = checker.check(sample)
                    cache.set(key, reason, lengths)
                counters[split][reason] += 1
                if reason == "ok":
                    if not sample.path.is_file():
                        raise FileNotFoundError(f"Cached accepted source is now missing: {sample.path}")
                    accepted[split].append(sample)
                if i % 1000 == 0:
                    cache.flush()
                    print(f"FILTER {split}: tested={i:,}, pass={len(accepted[split]):,} "
                          f"target={caps[split]:,}", flush=True)
            print(f"FILTER {split}: accepted={len(accepted[split])}, "
                  f"target={caps[split]}, checked={sum(counters[split].values())}", flush=True)
    finally:
        cache.flush()
    return accepted, counters


def policy_digest(cfg, msha, ssha):
    spec = [CACHE_VERSION, msha, ssha, "cpp", 512, "raw+ast",
            int(cfg.get("selection_seed", 42)),
            cfg["training"]["bert"]["pretrained"],
            cfg["training"]["codebert"]["pretrained"]]
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:20]


def load_or_filter(manifest, split, data_dir, artifacts, cfg, msha, ssha):
    base = artifacts / "short512_study"
    key = policy_digest(cfg, msha, ssha)
    pool_file = base / (
        f"accepted_cpp_{key}_factor{cfg['candidate_factor']}"
        f"_train{max(cfg['train_sizes'])}_valid{cfg['caps']['valid']}"
        f"_test{cfg['caps']['test']}.json"
    )
    candidates = None
    if pool_file.is_file():
        raw = json.loads(pool_file.read_text(encoding="utf-8"))
        print(f"REUSE FILTERED: {pool_file}", flush=True)
        from src.language_size_study import unserial_sample
        result = {split_name: [unserial_sample(r, data_dir) for r in raw[split_name]]
                  for split_name in SPLITS}
        verify_groups(result, split)
        return result, raw.get("_rejections", {})
    candidates = load_candidates_or_build(manifest, data_dir, split, artifacts, cfg, msha, ssha)
    db = DecisionCache(base / f"decisions_cpp_{key}.sqlite")
    try:
        checker = FourWayLengthChecker(cfg["training"], token_limit=512)
        caps = {"train": max(cfg["train_sizes"]),
                "valid": int(cfg["caps"]["valid"]),
                "test": int(cfg["caps"]["test"])}
        groups, counts = selected_dataset(candidates, db, checker, caps)
    finally:
        db.close()
    verify_groups(groups, split)
    from src.language_size_study import serial_sample
    data = {split_name: [serial_sample(s) for s in groups[split_name]]
            for split_name in SPLITS}
    data["_rejections"] = {split_name: dict(counts[split_name]) for split_name in SPLITS}
    base.mkdir(parents=True, exist_ok=True)
    tmp = pool_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    tmp.replace(pool_file)
    print(f"FILTERED CACHED: {pool_file}", flush=True)
    return groups, data["_rejections"]


def run_study(args):
    cfg_path = Path(args.config).resolve()
    cfg = read_yaml(cfg_path)
    if args.candidate_factor is not None:
        cfg["candidate_factor"] = args.candidate_factor
    sizes = effective_config(cfg)
    if args.sizes:
        sizes = sorted(set(args.sizes))
        if min(sizes) <= 0:
            raise ValueError("--sizes must be positive")
    # Cache needs to include requested MAX, so equivalent 20k selection is reused
    # even when running only a 6k condition. Never overwrite default settings.
    cfg["train_sizes"] = sizes
    root = cfg_path.parent.parent
    artifacts = root / cfg.get("artifacts_dir", "artifacts")
    output = root / cfg.get("outputs_dir", "outputs")
    data = resolve_data_dir(root, cfg, args.data_dir)
    manifest, split_file, msha, ssha = select_manifest_pair(
        artifacts, 50, 149, args.manifest, args.split_file,
    )
    split = load_split(split_file)
    print("EXACT DATASET: abc050..abc149 / C++ / 100 contests", flush=True)
    print(f"MANIFEST: {manifest}\nSPLIT: {split_file}", flush=True)
    print("FILTER: BERT(raw,AST) AND CodeBERT(raw,AST) must ALL fit within 512 tokens", flush=True)
    groups, counts = load_or_filter(manifest, split, data, artifacts, cfg, msha, ssha)
    print("ELIGIBLE:", {name:len(groups[name]) for name in SPLITS}, flush=True)
    print("REJECTION SUMMARY:", counts, flush=True)
    # Immutable per-selection audit, including tokenizer settings and outcomes.
    audit = {
        "filter": "all_four_raw_ast <=512 incl_special_tokens",
        "manifest_sha256": msha, "split_sha256": ssha,
        "seed": cfg.get("selection_seed", 42),
        "models": {t: cfg["training"][t]["pretrained"] for t in ("bert", "codebert")},
        "accepted": {s: len(groups[s]) for s in SPLITS},
        "rejected": counts,
    }
    audit_dir = artifacts / "short512_study"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / (
        f"audit_{policy_digest(cfg, msha, ssha)}_factor{cfg['candidate_factor']}"
        f"_train{max(cfg['train_sizes'])}.json"
    )
    if not audit_path.is_file():
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"AUDIT: {audit_path}", flush=True)
    conditions = list(grouped_sizes("cpp", groups, sizes,
                                   int(cfg["caps"]["valid"]),
                                   int(cfg["caps"]["test"])))
    if not conditions:
        if any(counts.get(sp, {}).get("missing_language_metadata", 0) > 0
               for sp in SPLITS):
            print("WARNING: missing submission language metadata were detected. "
                  "Check the data_dir for .json files before raising candidate-factor.", flush=True)
        raise ValueError(
            "Not enough accepted samples to run any condition. "
            "Try --candidate-factor 24 after checking data_dir; "
            "do NOT silently relabel smaller training sets."
        )
    models = make_experiments()
    names = args.models or list(EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f"Unknown model(s): {sorted(unknown)}")
    lengths = args.lengths or [512]
    if not set(lengths) <= {256, 512}:
        raise ValueError("--lengths can contain only 256 and 512")
    lengths = sorted(set(lengths))
    selected = []
    for n, subset in conditions:
        verify_groups(subset, split)
        dsid = dataset_identity(msha, ssha, subset)
        selected.append((n, subset, dsid))
        print(f"CONDITION n={n:,} / valid={len(subset['valid'])} "
              f"/ test={len(subset['test'])} / dataset_id={dsid[:12]}", flush=True)
    print(f"PLAN: {len(selected)} datasets x {len(names)} models x "
          f"{len(lengths)} input lengths = {len(selected)*len(names)*len(lengths)} runs", flush=True)
    print("Train/valid/test IDs shared across every model and input length. ",
          "10 fixed epochs, no early stopping.", flush=True)
    if args.prepare_only:
        print("PREPARE ONLY: no model training performed.")
        return []
    runs = []
    failures = []
    summary_path = comparison_dir(output, "short512") / "comparison.csv"
    for n, samples, dsid in selected:
        sample_file = artifacts / "short512_study" / f"samples_cpp_{n}_{dsid[:16]}.json"
        if not sample_file.exists():
            write_selection(sample_file, samples)
        for length in lengths:
            for name in names:
                exp = models[name]
                settings = {"seed": int(cfg.get("selection_seed", 42)),
                            **cfg["training"][exp["model"]]}
                settings.update(exp.get("training", {}))
                settings.update({"max_length": int(length), "early_stopping": False,
                                 "short512_filter": "all_four_representations",
                                 "short512_filter_limit": 512})
                # No early stopping or automatic time-based termination.
                settings.pop("patience", None)
                dir_name = f"short512_cpp_n{n}_L{length}"
                experiment_name = f"{dir_name}__{name}"
                prior = None if args.force_retrain else completed_run(
                    output, experiment_name, dsid, exp, settings,
                )
                try:
                    if prior:
                        print(f"REUSE RUN: {prior}", flush=True)
                        run_dir = prior
                    else:
                        print(f"TRAIN {experiment_name}", flush=True)
                        run_dir = run_one(
                            output=output, dataset_name=dir_name, groups=samples,
                            selection_file=sample_file, manifest_path=manifest,
                            split_path=split_file, dataset_id=dsid, exp=exp,
                            settings=settings,
                            contests_used=[f"abc{i:03d}" for i in range(50, 150)],
                            split_seed=split.get("seed"),
                            caps={"train": n, "valid": len(samples["valid"]),
                                  "test": len(samples["test"])},
                        )
                    if prior is None and not args.keep_all_checkpoints:
                        cleanup_checkpoints(run_dir)
                    runs.append(run_dir)
                    write_summary(summary_path, runs)
                except Exception as ex:
                    error = f"{experiment_name}: {type(ex).__name__}: {ex}"
                    failures.append(error)
                    print(f"FAILED {error}", flush=True)
    if failures:
        raise RuntimeError("Some runs failed; completed results preserved: " + "; ".join(failures))
    print(f"COMPLETE: {summary_path}", flush=True)
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description="C++ <=512 token study, 4 paired BERT input representations")
    ap.add_argument("--config", default="configs/short512_study.yaml")
    ap.add_argument("--data-dir", help="Source code directory override")
    ap.add_argument("--manifest", help="Exact 100-contest manifest override")
    ap.add_argument("--split-file", help="Matching split override")
    ap.add_argument("--sizes", nargs="+", type=int, help="Training sample counts")
    ap.add_argument("--lengths", nargs="+", type=int, choices=(256, 512))
    ap.add_argument("--models", nargs="+", choices=EXPERIMENTS)
    ap.add_argument("--candidate-factor", type=int,
                    help="Override candidate factor (e.g., 24 if too few pass)")
    ap.add_argument("--prepare-only", action="store_true", help="Cache the eligible dataset; do not train")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--keep-all-checkpoints", action="store_true")
    args = ap.parse_args(argv)
    return run_study(args)


if __name__ == "__main__":
    main()
