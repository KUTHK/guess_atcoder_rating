"""Planning, reproducibility and non-overwrite tests for the 100-contest suite."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from src.halfday import choose_epochs
from src.prepare_100 import contest_names


def config():
    path = Path(__file__).parents[1] / "configs" / "halfday.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return cfg


def inputs():
    return [("mixed_ast", {}, {}, {"train": 6000, "valid": 800, "test": 800}, {}, "id")]


def test_25_epochs_when_estimate_fits():
    epochs, estimate, budget = choose_epochs(inputs(), config())
    assert epochs == 25
    assert estimate < budget


def test_fallback_has_at_least_10_epochs():
    cfg = config()
    cfg["budget"]["hours"] = 7.5
    epochs, estimate, budget = choose_epochs(inputs(), cfg)
    assert 10 <= epochs < 25
    assert estimate <= budget


def test_fail_before_training_if_minimum_cannot_fit():
    cfg = config()
    cfg["budget"]["hours"] = 1
    with pytest.raises(ValueError, match="Even 10 epochs"):
        choose_epochs(inputs(), cfg)


def test_auto_100_selects_first_100_abc(tmp_path):
    for idx in range(1, 103):
        folder = tmp_path / f"abc{idx:03d}"
        folder.mkdir()
        (folder / "metadata.json").write_text("{}", encoding="utf-8")
    chosen = contest_names(tmp_path)
    assert len(chosen) == 100
    assert chosen[0] == "abc001" and chosen[-1] == "abc100"


def test_prepare_100_is_repeatable_and_never_overwrites(tmp_path):
    from src.prepare_100 import prepare
    import json

    data = tmp_path / "data"
    data.mkdir()
    for i in range(100):
        contest = data / f"abc{i+1:03d}"
        contest.mkdir()
        rows = []
        for j in range(4):
            user = f"user{j}"
            rows.append({"UserScreenName": user, "Rating": 300 + j*100, "IsRated": True})
            folder = contest / user
            folder.mkdir()
            (folder / f"{i*10+j}.txt").write_text("print(123)\n", encoding="utf-8")
        (contest / "metadata.json").write_text(json.dumps({"results": rows}), encoding="utf-8")
    conf = tmp_path / "configs"
    conf.mkdir()
    config_path = conf / "halfday.yaml"
    config_path.write_text("data_dir: data\nartifacts_dir: artifacts\nselection_seed: 42\n", encoding="utf-8")
    first = prepare(config_path)
    second = prepare(config_path)
    assert first == second
    newer = prepare(config_path, force_new=True)
    assert newer[0] != first[0] and newer[1] != first[1]
    assert all(path.is_file() for path in (*first, *newer))
