"""A study keeps its shared features and comparison table together.

runs.json maps each study member to its dataset-first run, relative to outputs/.
Existing studies and explicit custom output directories keep their own layout.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re

from .run_layout import comparison_dir, component, make_run_dir, tracked_run
from .sample_filter import sample_fingerprints


def study_dir(project, study, explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    folder = comparison_dir(Path(project) / "outputs", study)
    (folder / "runs.json").write_text("{}", encoding="utf-8")
    return folder


def members(folder):
    path = folder / "runs.json"
    if not path.is_file():
        return {}
    if folder.parent.parent.name != "comparisons":
        raise ValueError(f"Expected outputs/comparisons/<study>/<run>: {folder}")
    return json.loads(path.read_text(encoding="utf-8"))


def study_path(folder, key):
    """Resolve both historical nested results and portable study references."""
    key = Path(key)
    for part in key.parts:
        component(part)
    target = members(folder).get(key.as_posix())
    if target is None:
        return folder / key
    root = folder.parents[2].resolve()
    path = (root / target).resolve()
    if not path.is_relative_to(root) or len(path.relative_to(root).parts) != 6:
        raise ValueError(f"Invalid result reference: {target}")
    metadata = path / "metadata.json"
    if not metadata.is_file() or json.loads(metadata.read_text(encoding="utf-8")).get("status") != "completed":
        raise FileExistsError(f"Study member is incomplete: {path}. Start a new study to retry.")
    return path


def selection_id(groups, reference=None):
    """Give legacy selections without a full ID a stable ID based on samples."""
    if isinstance(reference, str) and re.fullmatch("[0-9a-f]{64}", reference):
        return reference
    payload = {"reference": reference, "samples": sample_fingerprints(groups)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def study_run(folder, key, *, groups, dataset_id, task, representation, model,
              cfg, label=None, seed=42, extra=None):
    index = folder / "runs.json"
    if not index.exists():
        dest = study_path(folder, key)
        dest.mkdir(parents=True, exist_ok=False)
        yield dest
        return

    mapping = members(folder)
    if key in mapping:
        raise FileExistsError(f"Study already has a run for {key}: {study_path(folder, key)}")
    outputs = folder.parents[2]
    dest, info = make_run_dir(
        outputs, dataset_id=selection_id(groups, dataset_id), label=label,
        experiment={"model": model, "representation": representation}, cfg=cfg, task=task)
    settings = {**cfg, "loss": info["loss_config"]}
    info.update(experiment=key, study=folder.parent.name,
                comparison_dir=folder.relative_to(outputs).as_posix(),
                samples={k: len(rows) for k, rows in groups.items()},
                sample_fingerprints=sample_fingerprints(groups), training_seed=seed,
                training_config=settings)
    if extra:
        info["study_options"] = extra
    mapping[key] = dest.relative_to(outputs).as_posix()
    tmp = index.with_suffix(".tmp")
    tmp.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    tmp.replace(index)
    with tracked_run(outputs, dest, info, {"training": settings, "study_options": extra or {}}):
        yield dest
