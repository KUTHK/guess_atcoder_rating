"""Compact manifest: one JSONL row per contest, one rating per user."""
import json
from collections import Counter
from pathlib import Path


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def first_value(row, keys, default=None):
    return next((row[k] for k in keys if row.get(k) not in (None, "")), default)


def rating(row):
    value = first_value(row, ("Rating", "NewRating", "OldRating"))
    try:
        value = float(value)
        return value if 0 < value < float("inf") else None
    except (TypeError, ValueError):
        return None


def submission_info(path):
    item = read_json(path, {}) or {}
    if not isinstance(item, dict):
        return "", ""
    problem = first_value(item, ("problem_id", "ProblemID", "ProblemId", "problem"), "")
    language = first_value(item, ("language", "Language", "LanguageName", "ProgrammingLanguage"), "")
    return str(problem), str(language)


def build(data_dir, output, *, full_metadata=False, rated_only=True, contest_ids=None):
    """Create a manifest for selected contests (or all if none specified)."""
    data_dir, output = Path(data_dir), Path(output)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"AtCoder data directory not found: {data_dir}")
    if contest_ids:
        wanted = sorted(set(contest_ids))
        if any(not name or Path(name).name != name or "\\" in name for name in wanted):
            raise ValueError("Contest IDs must be directory names (e.g. abc100)")
        contest_dirs = [data_dir / name for name in wanted]
        missing = [p.name for p in contest_dirs if not p.is_dir()]
        if missing:
            raise ValueError(f"Contest directories not found: {', '.join(missing)}")
    else:
        contest_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with output.open("x", encoding="utf-8") as stream:  # never overwrite an existing manifest
        header = {"_meta": {"version": 1, "format": "contest-grouped", "c": "contest_id",
                            "u": "users: user_id -> [rating, submissions]",
                            "s": "submission_id or [submission_id, problem_index, language_index]",
                            "p": "problem_ids", "l": "languages"}}
        stream.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
        for contest in contest_dirs:
            metadata = read_json(contest / "metadata.json")
            results = metadata if isinstance(metadata, list) else metadata.get("results", metadata.get("Results", [])) if isinstance(metadata, dict) else []
            if not isinstance(results, list):
                counts["invalid_contests"] += 1
                continue
            rated = {}
            for row in results:
                if not isinstance(row, dict) or (rated_only and row.get("IsRated") is False):
                    continue
                name, score = row.get("UserScreenName"), rating(row)
                if name is not None and score is not None:
                    rated[str(name)] = score
            users, problems, languages = {}, [], []
            pidx, lidx = {}, {}
            for user_dir in contest.iterdir():
                if not user_dir.is_dir() or user_dir.name not in rated:
                    continue
                submissions = []
                for source in user_dir.glob("*.txt"):
                    counts["source_files"] += 1
                    if full_metadata:
                        problem, language = submission_info(source.with_suffix(".json"))
                        for name, table, index in ((problem, problems, pidx), (language, languages, lidx)):
                            if name not in index:
                                index[name] = len(table)
                                table.append(name)
                        submissions.append([source.stem, pidx[problem], lidx[language]])
                    else:
                        submissions.append(source.stem)
                if submissions:
                    submissions.sort(key=lambda x: x[0] if isinstance(x, list) else x)
                    users[user_dir.name] = [rated[user_dir.name], submissions]
                    counts["kept"] += len(submissions)
            if users:
                item = {"c": contest.name, "u": users}
                if full_metadata:
                    item.update(p=problems, l=languages)
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts["contests"] += 1
    return dict(counts)


def contests(path):
    """Stream contest records; validate the compact format header."""
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header.get("_meta", {}).get("version") != 1:
            raise ValueError("Unsupported manifest version")
        for line in stream:
            if line.strip():
                yield json.loads(line)
