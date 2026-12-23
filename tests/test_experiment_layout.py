"""Offline tests for the new output contract and configurable losses."""
import csv
import json

import pytest

from src.common.losses import loss_spec
from src.common.run_layout import dataset_folder, make_run_dir, objective_name
from src.experiment_index import collect, write_index
from src.plot_results import newest_run

DATA_ID = "1" * 64


def test_run_layout_semantics_and_unique_ids(tmp_path):
    exp = {"name": "codebert_ast", "model": "codebert", "features": "ast_tokens"}
    cfg = {"loss": {"name": "huber", "delta": 1.0}}
    first, info1 = make_run_dir(tmp_path, dataset_id=DATA_ID, experiment=exp, cfg=cfg,
                                label="study_cpp_n20000_L512")
    second, info2 = make_run_dir(tmp_path, dataset_id=DATA_ID, experiment=exp, cfg=cfg,
                                 label="study_cpp_n20000_L256")
    assert first != second
    assert first.is_dir() and second.is_dir()
    assert first.relative_to(tmp_path).parts[:5] == (
        "study_cpp_n20000_" + DATA_ID[:12], "regression", "ast_tokens", "codebert", "huber")
    assert info1["run_id"] != info2["run_id"]
    assert info1["dataset_id"] == DATA_ID
    assert dataset_folder(DATA_ID, "study_cpp_n20000_base") == info1["dataset_folder"]


def test_loss_validations_and_native_models():
    assert loss_spec({}, default="mse") == {"name": "mse"}
    assert loss_spec({"loss": {"name": "huber", "delta": 2}}, default="mse") == {
        "name": "huber", "delta": 2.0}
    assert objective_name({}, "random_forest") == "native"
    assert objective_name({}, "ast_mlp") == "mse"
    with pytest.raises(ValueError, match="does not support"):
        objective_name({"loss": "mae"}, "random_forest")
    with pytest.raises(ValueError, match="only its native"):
        objective_name({"loss": "mae"}, "ast_mlp")
    for bad in ({"name": "huber", "delta": 0},
                {"name": "huber", "delta": -1},
                {"name": "huber", "delta": "1"},
                {"name": "focal", "gamma": -2},
                {"name": "mse", "unexpected": 4}):
        with pytest.raises(ValueError):
            loss_spec({"loss": bad}, default="mse")
    with pytest.raises(ValueError, match="SHA-256"):
        dataset_folder("unverified")
    with pytest.raises(ValueError, match="Unsafe"):
        dataset_folder(DATA_ID, "../escape")


def test_torch_regression_and_classification_objectives():
    torch = pytest.importorskip("torch")
    from src.common.losses import classification_loss, regression_loss

    p = torch.tensor([1.0, 2.0], requires_grad=True)
    y = torch.tensor([2.0, 4.0])
    assert regression_loss({})(p, y).item() == pytest.approx(2.5)
    assert regression_loss({"loss": "mae"})(p, y).item() == pytest.approx(1.5)
    assert regression_loss({"loss": {"name": "huber", "delta": 1.0}})(p, y).item() == pytest.approx(1.0)
    logits = torch.tensor([[1.0, 3.0], [3.0, 1.0]], requires_grad=True)
    target = torch.tensor([1, 0])
    ce = classification_loss({})(logits, target)
    assert ce.item() == pytest.approx(torch.nn.functional.cross_entropy(logits, target).item())
    focal0 = classification_loss({"loss": {"name": "focal", "gamma": 0}})(logits, target)
    assert focal0.item() == pytest.approx(ce.item())
    focal = classification_loss({"loss": {"name": "focal", "gamma": 2}})(logits, target)
    assert focal.item() < ce.item()
    focal.backward()
    assert torch.isfinite(logits.grad).all()


def test_index_reads_new_and_legacy_outputs(tmp_path):
    output = tmp_path / "outputs"
    exp = {"name": "bert_raw", "model": "bert", "features": "code_tokens"}
    run, info = make_run_dir(output, dataset_id=DATA_ID, experiment=exp, cfg={})
    info.update(status="completed", experiment="bert_raw", samples={"train": 50, "valid": 10, "test": 10})
    (run / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({"validation": {"mae": 101},
                                                  "test": {"mae": 123, "rmse": 145}}))
    (run / "history.csv").write_text("epoch,train_loss\n1,0.1\n")
    assert newest_run(output, "bert_raw") == run
    legacy = output / "old_experiment" / "20250101"
    legacy.mkdir(parents=True)
    (legacy / "run_info.json").write_text(json.dumps({"status": "completed", "experiment": "old"}))
    rows = collect(output)
    assert len(rows) == 2
    assert next(r for r in rows if r["model"] == "bert")["test_mae"] == 123
    dest = write_index(output)
    with dest.open(newline="", encoding="utf-8-sig") as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 2
    assert data[0]["run_dir"] or data[1]["run_dir"]
    assert "run_id" in data[0]


def test_python_cli_dispatch_is_independent_of_bat(monkeypatch):
    import sys
    from src import cli

    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda args: calls.append(args) or 0)
    assert cli.main(["train", "--experiment", "bert_raw"]) == 0
    assert calls[-1] == [sys.executable, "-m", "src.run", "train", "--experiment", "bert_raw"]
    assert cli.main(["language-size", "--help"]) == 0
    assert calls[-1][-1] == "--help"


def test_study_reuse_requires_the_effective_training_configuration(tmp_path):
    from src.common.run_layout import write_metadata
    from src.halfday import study_settings
    from src.language_size_study import completed_run

    exp = {"name": "bert_raw", "model": "bert", "features": "code_tokens", "preprocessing": []}
    name = "study_cpp_n20_L256__bert_raw"
    settings = {"max_length": 256, "epochs": 2, "loss": "huber"}
    run, info = make_run_dir(tmp_path, dataset_id=DATA_ID, experiment=exp, cfg=settings)
    info.update(status="completed", experiment=name, training_config=study_settings(exp, settings))
    write_metadata(run, info)
    (run / "metrics.json").write_text('{"test":{"mae":4}}')
    assert completed_run(tmp_path, name, DATA_ID, exp, settings) == run
    equivalent = {**settings, "loss": {"name": "huber", "delta": 1}}
    assert completed_run(tmp_path, name, DATA_ID, exp, equivalent) == run
    for loss in (None, "mse", "mae", {"name": "huber", "delta": 2}):
        other = {**settings, "loss": loss} if loss else {k: v for k, v in settings.items() if k != "loss"}
        assert completed_run(tmp_path, name, DATA_ID, exp, other) is None
    for change in ({"features": "ast_tokens"}, {"preprocessing": ["remove_comments"]}):
        assert completed_run(tmp_path, name, DATA_ID, {**exp, **change}, settings) is None
    info["training_config"]["loss"] = {"name": "mae"}
    info["loss"] = "mae"
    write_metadata(run, info)
    assert completed_run(tmp_path, name, DATA_ID, exp, {"max_length": 256, "epochs": 2}) is None


def test_mixed_results_failure_and_index_recovery(tmp_path):
    from src.common.run_layout import tracked_run
    from src.run import compare

    outputs = tmp_path / "outputs"
    for task in ("classification_binary", "regression"):
        run, info = make_run_dir(outputs, dataset_id=DATA_ID, experiment={"model": "bert"},
                                 task=task, cfg={})
        with tracked_run(outputs, run, info, {}):
            report = {"accuracy": .5, "macro_f1": .6} if task.startswith("class") else {"test": {"mae": 10}}
            (run / "metrics.json").write_text(json.dumps(report))
    failed, info = make_run_dir(outputs, dataset_id=DATA_ID, experiment={"model": "bert"}, cfg={})
    with pytest.raises(KeyboardInterrupt):
        with tracked_run(outputs, failed, info, {}):
            (failed / "metrics.json").write_text('{"test":{"mae": 0}}')
            raise KeyboardInterrupt
    with (outputs / "index.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert sum(row["status"] == "failed" for row in rows) == 1
    assert any(row["test_macro_f1"] == "0.6" for row in rows)
    (failed / "run_info.json").unlink()
    assert len(collect(outputs)) == 3
    summary = compare(outputs)
    with summary.open() as stream:
        row, = csv.DictReader(stream)
    assert row["mae"] == "10"
    assert compare(outputs) != summary


def test_portable_study_references_and_archive_plots(tmp_path):
    import zipfile
    from src.common.studies import study_dir, study_path, study_run
    from tools.plots.plot_cpp20000_8color_four_models import DataSource, CLASS_BASE

    groups = {split: [{"sample_id": split, "rating": 500.0}] for split in ("train", "valid", "test")}
    folder = study_dir(tmp_path, "color_classification")
    (folder / "run_info.json").write_text("{}")
    with study_run(folder, "bert", groups=groups, dataset_id=DATA_ID, label="mixed_ast",
                   task="classification_8color", representation="raw", model="bert",
                   cfg={"loss": "focal"}) as run:
        (run / "metrics.json").write_text('{"accuracy": 0.75}')
        (run / "predictions.csv").write_text("label,pred\n1,1\n")
    assert study_path(folder, "bert") == run
    assert run.parts[-5:-1] == ("classification_8color", "raw", "bert", "focal")
    assert collect(tmp_path / "outputs")[0]["gamma"] == 2.0
    archive = tmp_path / "results.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for file in (tmp_path / "outputs").rglob("*"):
            if file.is_file():
                stream.write(file, file.relative_to(tmp_path))
    for source in (tmp_path, archive):
        src = DataSource(source)
        try:
            assert src.run_names(CLASS_BASE) == [folder.name]
            assert src.json(f"{CLASS_BASE}/{folder.name}/bert/metrics.json")["accuracy"] == .75
        finally:
            src.close()


def test_raw_ast_plot_does_not_mix_training_losses(tmp_path):
    from src.common.run_layout import write_metadata
    from tools.plots.plot_cpp_regression_raw_vs_ast import DatasetSource, metric_pattern

    outputs = tmp_path / "outputs"
    for loss in ("mse", "huber"):
        run, info = make_run_dir(outputs, dataset_id=DATA_ID, experiment={"model": "codebert"},
                                 cfg={"loss": loss})
        info.update(status="completed", experiment="study_cpp_n6000_L256__codebert_raw")
        write_metadata(run, info)
        (run / "metrics.json").write_text(json.dumps({"loss": loss}))
        (run / "predictions.csv").write_text("sample_id,pred\n1,1\n")
    for loss in ("mse", "huber"):
        with DatasetSource(tmp_path, loss=loss) as source:
            key = source.select(metric_pattern(6000, "CodeBERT", "raw"))
            assert source.json(key)["loss"] == loss


def test_focal_saturated_logits_have_finite_gradient():
    torch = pytest.importorskip("torch")
    from src.common.losses import classification_loss
    logits = torch.tensor([[1000., -1000.], [1000., -1000.]], requires_grad=True)
    loss = classification_loss({"loss": {"name": "focal", "gamma": .5}},
                               weight=torch.tensor([1., 2.]))
    value = loss(logits, torch.tensor([0, 1]))
    value.backward()
    assert value.item() == pytest.approx(2000)
    assert torch.isfinite(logits.grad).all()


def test_legacy_windows_pointers_and_verified_selection(tmp_path):
    from src.cluster_sizes import load_reference
    from src.common.sample_filter import dataset_hash, sample_fingerprints
    from src.run import digest

    artifacts = tmp_path / "artifacts"
    (artifacts / "splits").mkdir(parents=True)
    manifest = artifacts / "manifest.jsonl"
    splits = ("train", "valid", "test")
    manifest.write_text('{"_meta":{"version":1}}\n' + json.dumps({
        "c": "abc", "u": {s: [700.0, ["1"]] for s in splits}}))
    split = artifacts / "splits" / "split.json"
    split.write_text(json.dumps({"manifest_sha256": digest(manifest), **{k: [k] for k in splits}}))
    (artifacts / "latest_split.txt").write_text(r"splits\split.json")
    ids = {k: [f"abc/{k}/1"] for k in splits}
    hashes = sample_fingerprints({k: [{"sample_id": ids[k][0], "rating": 700.0}] for k in splits})
    dsid = dataset_hash(digest(manifest), digest(split), hashes)
    folder = artifacts / "language_size_study"
    folder.mkdir()
    selected = folder / f"selection_cpp_1_{dsid[:12]}.json"
    selected.write_text(json.dumps(ids))
    assert load_reference(tmp_path, 1, 256)["dataset_id"] == dsid
    selected.write_text(json.dumps({**ids, "test": ids["valid"]}))
    with pytest.raises(FileNotFoundError):
        load_reference(tmp_path, 1, 256)
    assert not (tmp_path / "outputs").exists()
