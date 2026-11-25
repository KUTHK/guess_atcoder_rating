"""Reuse a valid 100-contest manifest/split, or create new non-overwriting files."""
import argparse
import json
from pathlib import Path
import re

from src.common import manifest, splits
from src.common.data_location import resolve_data_dir
from src.run import digest, latest, read_yaml, remember, unique


def contest_names(data_dir, *, contest_file=None, count=100):
    """Read an explicit contest list, or pick the first N available ABC contests."""
    if contest_file:
        names = [line.strip() for line in Path(contest_file).read_text(encoding="utf-8-sig").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if len(names) != count or len(set(names)) != count:
            raise ValueError(f"Contest list must have {count} distinct IDs (found {len(names)})")
    else:
        names = sorted((p.name for p in data_dir.iterdir()
                        if p.is_dir() and re.fullmatch(r"abc\d+", p.name, flags=re.I)
                        and (p / "metadata.json").is_file()),
                       key=lambda s: int(re.search(r"\d+", s).group()))[:count]
        if len(names) != count:
            raise ValueError(f"Only {len(names)} ABC contest directories with metadata.json found; "
                             f"need {count}. Supply --contest-file for other contest IDs.")
    missing = [name for name in names if not (data_dir / name / "metadata.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing contest metadata: {', '.join(missing[:10])}")
    return names


def existing_pair(artifacts, count, wanted=None):
    manifest_path = latest(artifacts, "manifest", artifacts / "manifest.jsonl")
    split_path = latest(artifacts, "split", artifacts / "splits.json")
    if not manifest_path.is_file() or not split_path.is_file():
        return None
    try:
        group = splits.load(split_path)
        if group.get("manifest_sha256") != digest(manifest_path):
            return None
        names = [item["c"] for item in manifest.contests(manifest_path)]
        if len(names) != count or (wanted is not None and set(names) != set(wanted)):
            return None
    except (ValueError, OSError, KeyError, json.JSONDecodeError):
        return None
    return manifest_path, split_path


def prepare(config_path, contest_file=None, count=100, force_new=False, data_dir_override=None):
    cfg_path = Path(config_path).resolve()
    cfg = read_yaml(cfg_path)
    root = cfg_path.parent.parent
    data_dir = resolve_data_dir(root, cfg, data_dir_override)
    artifacts = root / cfg.get("artifacts_dir", "artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    wanted = contest_names(data_dir, contest_file=contest_file, count=count) if contest_file else None
    if not force_new:
        pair = existing_pair(artifacts, count, wanted)
        if pair:
            print(f"REUSE {count} contests: manifest={pair[0]}, split={pair[1]}")
            return pair
    if wanted is None:
        wanted = contest_names(data_dir, count=count)
    output = unique(artifacts / f"manifest_{count}.jsonl")
    print(f"BUILD {count} contests -> {output}", flush=True)
    stats = manifest.build(data_dir, output, contest_ids=wanted,
                           rated_only=bool(cfg.get("rated_only", True)),
                           full_metadata=bool(cfg.get("full_submission_metadata", False)))
    actual = [x["c"] for x in manifest.contests(output)]
    if len(actual) != count:
        raise ValueError(f"Manifest contains {len(actual)} populated contests instead of {count}; "
                         "generated file is preserved but pointers were not updated")
    seed = int(cfg.get("selection_seed", 42))
    split_path = unique(artifacts / "splits" / f"{output.stem}_seed{seed}.json")
    split_stats = splits.build(output, split_path, seed=seed)
    remember(artifacts, "manifest", output)
    remember(artifacts, "split", split_path)
    selected = unique(artifacts / f"contests_{count}.txt")
    selected.write_text("\n".join(actual) + "\n", encoding="utf-8")
    print(f"SAVED manifest={output} ({stats}); split={split_path} ({split_stats}); "
          f"contest list={selected}", flush=True)
    return output, split_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare 100 contests without overwriting anything")
    ap.add_argument("--config", default="configs/halfday.yaml")
    ap.add_argument("--contest-file", help="Optional text file with exactly 100 contest IDs")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--data-dir", help="Directory containing contest folders and source files")
    ap.add_argument("--force-new", action="store_true", help="Create new manifest/split even if valid pair exists")
    args = ap.parse_args(argv)
    prepare(args.config, args.contest_file, args.count, args.force_new, args.data_dir)


if __name__ == "__main__":
    main()
