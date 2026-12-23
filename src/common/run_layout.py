"""Shared experiment paths, configuration and run lifecycle."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from uuid import uuid4
import warnings

import yaml

from .losses import CLASSIFICATION_LOSSES, REGRESSION_LOSSES, loss_spec

_TRANSFORMERS = {"bert", "codebert"}
_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", re.I)


def component(value: str) -> str:
    """Accept a single portable path component, including on Windows."""
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
            or value.endswith(".") or _RESERVED.fullmatch(value)):
        raise ValueError(f"Unsafe output path component: {value!r}")
    return value


def representation_name(experiment: dict) -> str:
    model = experiment.get("model")
    default = {"mean": "none", "linear": "tfidf", "random_forest": "tfidf",
               "ast_mlp": "ast_statistics"}.get(model, "raw")
    feature = experiment.get("representation", experiment.get("features", default))
    return component("raw" if feature == "code_tokens" else feature)


def dataset_folder(dataset_id: str, label: str | None = None) -> str:
    if not isinstance(dataset_id, str) or not re.fullmatch(r"[0-9a-f]{64}", dataset_id):
        raise ValueError("dataset_id must be a full SHA-256 hexadecimal digest")
    # Token length belongs to the model. Filtered short512 data has its own ID.
    stem = re.sub(r"_(?:L\d+|base)$", "", label or "dataset")
    return f"{component(stem)}_{dataset_id[:12]}"


def objective(cfg: dict, model: str, task: str = "regression") -> dict:
    if task not in {"regression", "classification_binary", "classification_8color", "clustering"}:
        raise ValueError(f"Unknown task: {task}")
    if model in _TRANSFORMERS and task != "clustering":
        regression = task == "regression"
        spec = loss_spec(cfg, default="mse" if regression else "cross_entropy")
        if spec["name"] not in (REGRESSION_LOSSES if regression else CLASSIFICATION_LOSSES):
            raise ValueError(f"Unsupported {task} loss: {spec['name']}")
        return spec
    if task == "regression" and model in {"mlp", "ast_mlp"}:
        spec = loss_spec(cfg, default="mse")
        if spec["name"] != "mse":
            raise ValueError("MLPRegressor supports only its native squared-error objective")
        return spec
    spec = loss_spec(cfg, default="native")
    if spec["name"] != "native":
        raise ValueError(f"Model {model!r} does not support a configurable training loss")
    return spec


def objective_name(cfg: dict, model: str, task: str = "regression") -> str:
    return objective(cfg, model, task)["name"]


def run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]


def comparison_dir(outputs, study):
    path = Path(outputs) / "comparisons" / component(study) / run_id()
    path.mkdir(parents=True, exist_ok=False)
    return path


def make_run_dir(output_root: Path, *, dataset_id: str, experiment: dict,
                 cfg: dict, label: str | None = None, task: str = "regression",
                 fixed_loss: str | None = None) -> tuple[Path, dict]:
    model = component(experiment["model"])
    representation = representation_name(experiment)
    spec = ({"name": component(fixed_loss)} if fixed_loss else objective(cfg, model, task))
    folder = dataset_folder(dataset_id, label)
    stamp = run_id()
    run = Path(output_root) / folder / component(task) / representation / model / spec["name"] / stamp
    run.mkdir(parents=True, exist_ok=False)
    return run, {"schema_version": 1, "dataset_folder": folder,
                 "dataset_id": dataset_id, "task": task, "representation": representation,
                 "model": model, "loss": spec["name"], "loss_config": spec, "run_id": stamp}


def git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=2, check=True)
        sha = proc.stdout.strip()
        return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None
    except (OSError, subprocess.SubprocessError):
        return None


def write_metadata(run: Path, info: dict) -> None:
    content = json.dumps(info, ensure_ascii=False, indent=2)
    for name in ("metadata.json", "run_info.json"):
        tmp = run / (name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(run / name)


@contextmanager
def tracked_run(outputs, run, info, snapshot):
    """Record interruptions too. An unavailable CSV must not ruin a trained model."""
    from src.experiment_index import write_index

    started = time.monotonic()
    info.update(status="running", git_commit=git_commit(),
                started_utc=datetime.now(timezone.utc).isoformat())
    write_metadata(run, info)
    try:
        config = yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False)
        for name in ("config.yaml", "config_snapshot.yaml"):
            (run / name).write_text(config, encoding="utf-8")
        yield info
    except BaseException as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        info.update(status="completed")
    finally:
        info.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=round(time.monotonic() - started, 3))
        write_metadata(run, info)
        try:
            if outputs is not None:
                write_index(outputs)
        except OSError as exc:
            warnings.warn(f"Could not refresh index.csv ({exc}). Run python -m src index later.")
