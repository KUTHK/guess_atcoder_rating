"""Convert compact manifest rows into lightweight, lazy code references."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from .manifest import contests, submission_info


@dataclass(frozen=True)
class Sample:
    contest: str
    user: str
    submission: str
    rating: float
    path: Path
    problem: str = ""
    language: str = ""

    @property
    def sample_id(self):
        return f"{self.contest}/{self.user}/{self.submission}"

    def source(self):
        return self.path.read_text(encoding="utf-8", errors="replace")

    @cached_property
    def _metadata_language(self):
        # Avoid reopening the same submission JSON for AST filtering and epochs.
        return submission_info(self.path.with_suffix(".json"))[1]

    def detected_language(self):
        return self.language or self._metadata_language


def load_samples(manifest, data_dir, split_users):
    allowed = set(split_users)
    base = Path(data_dir)
    result = []
    for item in contests(manifest):
        for user, (rating, submissions) in item["u"].items():
            if user not in allowed:
                continue
            for s in submissions:
                sid = s if isinstance(s, str) else str(s[0])
                problem = item["p"][s[1]] if isinstance(s, list) else ""
                language = item["l"][s[2]] if isinstance(s, list) else ""
                result.append(Sample(item["c"], user, sid, rating,
                                     base / item["c"] / user / f"{sid}.txt", problem, language))
    return result
