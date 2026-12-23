"""Verify saved sample selections without loading source files or training a model."""
import argparse
import json
from pathlib import Path

from src.common.manifest import contests
from src.common.sample_filter import dataset_hash, sample_fingerprints
from src.run import digest, latest

SPLITS = ("train", "valid", "test")
PATTERNS = ("language_size_study/selection_*.json", "short512_study/samples_*.json",
            "halfday/mixed_ast_*.json")


def selections(artifacts, patterns=PATTERNS):
    """Return only selections matching the current manifest, split, IDs and labels."""
    artifacts = Path(artifacts)
    manifest = latest(artifacts, "manifest", artifacts / "manifest.jsonl").resolve()
    split_file = latest(artifacts, "split", artifacts / "splits.json").resolve()
    split = json.loads(split_file.read_text(encoding="utf-8-sig"))
    msha, ssha = digest(manifest), digest(split_file)
    if split.get("manifest_sha256") != msha:
        raise ValueError("Current manifest and split do not match")
    users = {k: set(split.get(k, ())) for k in SPLITS}
    candidates = {}
    wanted = set()
    for pattern in patterns:
        for path in sorted(artifacts.glob(pattern)):
            ids = json.loads(path.read_text(encoding="utf-8-sig"))
            if not all(isinstance(ids.get(k), list) and ids[k] for k in SPLITS):
                continue
            all_ids = [sid for k in SPLITS for sid in ids[k]]
            if len(set(all_ids)) != len(all_ids):
                continue
            if any(users[k] and any(sid.split("/")[1] not in users[k] for sid in ids[k])
                   for k in SPLITS):
                continue
            candidates[path] = ids
            wanted.update(all_ids)
    if not candidates:
        return
    ratings = {}
    for item in contests(manifest):
        for user, (rating, submissions) in item["u"].items():
            for sub in submissions:
                sid = f"{item['c']}/{user}/{sub[0] if isinstance(sub, list) else sub}"
                if sid in wanted:
                    ratings[sid] = rating
    for path, ids in candidates.items():
        if any(sid not in ratings for k in SPLITS for sid in ids[k]):
            continue
        groups = {k: [{"sample_id": sid, "rating": ratings[sid]} for sid in ids[k]] for k in SPLITS}
        hashes = sample_fingerprints(groups)
        dataset_id = dataset_hash(msha, ssha, hashes)
        suffix = path.stem.rsplit("_", 1)[-1]
        if len(suffix) not in (12, 16) or not dataset_id.startswith(suffix):
            continue
        info = {"status": "prepared", "dataset_id": dataset_id, "manifest": str(manifest),
                "sample_ids_file": str(path.resolve()), "split_file": str(split_file),
                "sample_fingerprints": hashes, "manifest_sha256": msha, "split_sha256": ssha}
        yield {"size": len(ids["train"]), "run_dir": None, "run_info": info, "manifest": manifest,
               "selection": path.resolve(), "ids": ids, "dataset_id": dataset_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print("dataset_id    train  valid  test  valid_hash    test_hash     selection")
    matches = list(selections(args.artifacts))
    if not matches:
        raise FileNotFoundError("No verified sample selections for the current manifest and split")
    for item in sorted(matches, key=lambda r: (r["selection"].parent.name, r["size"])):
        hashes = item["run_info"]["sample_fingerprints"]
        counts = "  ".join(f"{len(item['ids'][k]):5}" for k in SPLITS)
        print(f"{item['dataset_id'][:12]}  {counts}  {hashes['valid'][:12]}  "
              f"{hashes['test'][:12]}  {item['selection'].name}")


if __name__ == "__main__":
    main()
