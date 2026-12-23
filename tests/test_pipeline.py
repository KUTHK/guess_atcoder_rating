import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.common.dataset import load_samples
from src.common.manifest import build, contests
from src.common.splits import build as split_build, load as split_load


@pytest.fixture
def sample_project(tmp_path):
    root = tmp_path
    for contest_no in range(2):
        contest = root / "data" / f"abc{100 + contest_no}"
        contest.mkdir(parents=True)
        results = []
        for n in range(12):
            user = f"user{n}"
            results.append({"UserScreenName": user, "IsRated": True,
                            "Rating": 400 + n * 100 + contest_no * 20})
            folder = contest / user
            folder.mkdir()
            for k in range(2):
                sid = f"{contest_no}{n:02d}{k}"
                (folder / f"{sid}.txt").write_text(
                    f"int main() {{ int n = {n}; for (int i=0; i<n; i++) n+=i; return n; }}\n",
                    encoding="utf-8")
                (folder / f"{sid}.json").write_text(json.dumps({
                    "problem_id": f"abc{100+contest_no}_a", "language": "C++ 17 (GCC)"}), encoding="utf-8")
        (contest / "metadata.json").write_text(json.dumps({"results": results}), encoding="utf-8")
    (root / "configs").mkdir()
    (root / "configs" / "experiments.yaml").write_text(
        "experiments:\n  - name: mean_baseline\n    model: mean\n"
        "  - name: linear_tfidf\n    model: linear\n    features: tfidf\n", encoding="utf-8")
    return root


def test_manifest_and_group_split(sample_project):
    root = sample_project
    index = root / "artifacts" / "manifest.jsonl"
    stats = build(root / "data", index)
    assert stats["kept"] == 48
    contents = list(contests(index))
    assert len(contents) == 2
    assert "p" not in contents[0]  # fast, minimal on-disk manifest
    assert len(contents[0]["u"]) == 12
    split_build(index, root / "artifacts" / "splits.json")
    groups = split_load(root / "artifacts" / "splits.json")
    assert set(groups["train"]).isdisjoint(groups["test"])
    assert len(set(groups["train"] + groups["valid"] + groups["test"])) == 12
    train = load_samples(index, root / "data", groups["train"])
    assert len(train) == len(groups["train"]) * 4
    assert train[0].detected_language().startswith("C++")


def test_full_manifest_metadata(sample_project):
    root = sample_project
    index = root / "artifacts" / "full.jsonl"
    build(root / "data", index, full_metadata=True)
    item = next(contests(index))
    assert item["p"] == ["abc100_a"]
    assert item["l"] == ["C++ 17 (GCC)"]
    sample = load_samples(index, root / "data", ["user0"])[0]
    assert sample.problem == "abc100_a"
    assert sample.language == "C++ 17 (GCC)"


def test_cli_baseline_and_linear(sample_project):
    root = sample_project
    config = root / "configs" / "experiments.yaml"
    for command, extra in (("manifest", []), ("split", []), ("train", []), ("compare", [])):
        subprocess.run([sys.executable, "-m", "src.run", command, "--config", str(config), *extra],
                       check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    output = root / "outputs"
    for name in ("mean_baseline", "linear_tfidf"):
        runs = [f.parent for f in output.rglob("run_info.json")
                if json.loads(f.read_text(encoding="utf-8")).get("experiment") == name]
        assert len(runs) == 1
        run = runs[0]
        assert run.relative_to(output).parts[1:5] == (
            "regression", "tfidf" if name == "linear_tfidf" else "none",
            "linear" if name == "linear_tfidf" else "mean", "native")
        metric = json.loads((run / "metrics.json").read_text())
        assert metric["test"]["samples"] > 0
        assert metric["test"]["mae"] >= 0
        assert 0 <= metric["test"]["color_accuracy"] <= 100
        for filename in ("predictions.csv", "history.csv", "learning_curves.png",
                         "rating_scatter.png", "run_info.json", "config_snapshot.yaml"):
            assert (run / filename).is_file(), filename
        assert (run / "config.yaml").is_file()
        assert (run / "metadata.json").is_file()
        info = json.loads((run / "run_info.json").read_text())
        assert json.loads((run / "metadata.json").read_text()) == info
        assert info["contests"] == ["abc100", "abc101"]
        assert info["training_seed"] == 42
        assert info["split_seed"] == 42
        assert info["manifest_sha256"]
        assert info["status"] == "completed"
    assert len(list(output.glob("comparisons/regression/*/comparison.csv"))) == 1
    import csv
    with (output / "index.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(r["status"] == "completed" and r["test_fingerprint"] for r in rows)



def test_manifest_selected_contests(sample_project):
    root = sample_project
    index = root / "artifacts" / "manifest.jsonl"
    stats = build(root / "data", index, contest_ids=["abc101", "abc101"])
    assert stats["contests"] == 1
    assert stats["kept"] == 24
    assert [item["c"] for item in contests(index)] == ["abc101"]
    split_build(index, root / "artifacts" / "splits.json")
    groups = split_load(root / "artifacts" / "splits.json")
    assert len(load_samples(index, root / "data", groups["train"])) == len(groups["train"]) * 2

    before = index.read_bytes()
    with pytest.raises(ValueError, match="not found"):
        build(root / "data", index, contest_ids=["abc999"])
    assert index.read_bytes() == before  # typo should never destroy the old manifest


def test_cli_contest_filter_and_config_precedence(sample_project):
    root = sample_project
    config = root / "configs" / "experiments.yaml"
    config.write_text("contests: [abc100]\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
    project_root = Path(__file__).resolve().parents[1]

    def run_manifest(*extra):
        subprocess.run([sys.executable, "-m", "src.run", "manifest", "--config", str(config), *extra],
                       check=True, cwd=project_root, capture_output=True, text=True)
        latest = root / "artifacts" / (root / "artifacts" / "latest_manifest.txt").read_text().strip()
        return latest, [item["c"] for item in contests(latest)]

    first, ids = run_manifest()
    assert ids == ["abc100"]
    before = first.read_bytes()
    second, ids = run_manifest("--contest", "abc101")
    assert ids == ["abc101"]
    assert first.read_bytes() == before  # old manifest preserved
    assert second != first
    third, ids = run_manifest("--contests", "abc101", "abc100")
    assert ids == ["abc100", "abc101"]
    assert third not in (first, second)


def test_ast_transforms_if_available(sample_project):
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_language_pack")
    from src.common.preprocess import apply
    from src.common.ast import statistics
    code = 'int main(){ const char* s = "// not a comment"; // real comment\n return 1; }'
    clean = apply(code, "C++", ["remove_comments"])
    assert '"// not a comment"' in clean
    assert "real comment" not in clean
    assert statistics(clean, "C++")["node_count"] > 0


def test_manifest_does_not_overwrite(sample_project):
    root = sample_project
    path = root / "artifacts" / "manifest.jsonl"
    build(root / "data", path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        build(root / "data", path)
    assert path.read_bytes() == original


def test_config_override_and_run_versions(sample_project):
    root = sample_project
    cfg = root / "configs" / "experiments.yaml"
    training = root / "configs" / "training.yaml"
    training.write_text("seed: 99\nlinear:\n  alpha: 0.5\n", encoding="utf-8")
    project_root = Path(__file__).resolve().parents[1]
    for command in ("manifest", "split", "train", "train"):
        subprocess.run([sys.executable, "-m", "src.run", command, "--config", str(cfg),
                        "--training-config", str(training), "--experiment", "linear_tfidf"],
                       check=True, cwd=project_root, capture_output=True, text=True)
    runs = sorted(f.parent for f in (root / "outputs").rglob("run_info.json")
                  if json.loads(f.read_text(encoding="utf-8")).get("experiment") == "linear_tfidf")
    assert len(runs) == 2
    for run in runs:
        info = json.loads((run / "run_info.json").read_text())
        assert info["training_seed"] == 99
        assert info["training_config"]["alpha"] == 0.5
        assert info["status"] == "completed"


def test_split_manifest_mismatch_is_detected(sample_project):
    root = sample_project
    cfg = root / "configs" / "experiments.yaml"
    project_root = Path(__file__).resolve().parents[1]
    for command, options in (("manifest", ["--contest", "abc100"]), ("split", []),
                             ("manifest", ["--contest", "abc101"])):
        subprocess.run([sys.executable, "-m", "src.run", command, "--config", str(cfg), *options],
                       check=True, cwd=project_root, capture_output=True, text=True)
    last_manifest = root / "artifacts" / (root / "artifacts" / "latest_manifest.txt").read_text().strip()
    cmd = [sys.executable, "-m", "src.run", "train", "--config", str(cfg),
           "--experiment", "mean_baseline", "--manifest", str(last_manifest)]
    completed = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "different manifest" in completed.stderr


@pytest.mark.parametrize("loss", ["mse", "mae", {"name": "huber", "delta": .75}])
def test_codebert_checkpoints_and_history_with_stub(sample_project, monkeypatch, loss):
    """Run the real training loop with a tiny local Transformer-compatible stub."""
    import csv
    import types
    import torch
    from src.models.codebert.train import fit_predict

    class TinyTokenizer:
        def __call__(self, texts, padding, truncation, max_length, return_tensors):
            lengths = [min(16, max_length, len(text) // 10 + 1) for text in texts]
            ids = torch.zeros(len(texts), max(lengths), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, length in enumerate(lengths):
                ids[i, :length] = (i + length) % 25 + 1
                mask[i, :length] = 1
            return {"input_ids": ids, "attention_mask": mask}

    class TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=8)
            self.embedding = torch.nn.Embedding(64, 8)

        def forward(self, input_ids, attention_mask):
            return types.SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda _: TinyTokenizer())
    module.AutoModel = types.SimpleNamespace(from_pretrained=lambda _: TinyEncoder())
    monkeypatch.setitem(sys.modules, "transformers", module)

    root = sample_project
    index = root / "artifacts" / "manifest.jsonl"
    build(root / "data", index)
    split_path = root / "artifacts" / "splits.json"
    split_build(index, split_path)
    group = split_load(split_path)
    samples = [load_samples(index, root / "data", group[k]) for k in ("train", "valid", "test")]
    output = root / "mock_codebert"
    output.mkdir()
    predictions, validation = fit_predict(*samples, {
        "seed": 42, "epochs": 2, "patience": 3, "batch_size": 8,
        "pretrained": "tiny", "device": "cpu", "features": "code_tokens", "loss": loss,
    }, output)
    assert len(predictions) == len(samples[2])
    assert validation["samples"] == len(samples[1])
    assert (output / "checkpoints" / "epoch_001.pt").is_file()
    assert (output / "checkpoints" / "epoch_002.pt").is_file()
    assert (output / "best" / "best_epoch.txt").is_file()
    assert (output / "learning_curves.png").is_file()
    with (output / "history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all("valid_ac" in row and "valid_loss" in row for row in rows)
    best_epoch = int((output / "best/best_epoch.txt").read_text())
    assert best_epoch == int(min(rows, key=lambda r: float(r["valid_mae"]))["epoch"])
    assert validation["mae"] == pytest.approx(float(rows[best_epoch - 1]["valid_mae"]))
