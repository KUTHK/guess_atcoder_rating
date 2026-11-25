"""Network-free smoke tests for the C++20k CodeBERT RMAE regression patch."""
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
import yaml


def load_module(monkeypatch):
    # Production src.cluster and src.cluster_sizes are provided by the prior
    # clustering-size patch; provide only the import surface for unit tests.
    cluster_stub = types.ModuleType('src.cluster')
    cluster_stub.code_dir = lambda project, cfg, override=None: Path(override or project / 'files')
    cluster_stub.fetch_records = lambda manifest, ids, data_root: {}
    sizes_stub = types.ModuleType('src.cluster_sizes')
    sizes_stub.load_reference = lambda project, n, max_length, reference=None: {}
    monkeypatch.setitem(sys.modules, 'src.cluster', cluster_stub)
    monkeypatch.setitem(sys.modules, 'src.cluster_sizes', sizes_stub)
    import src.codebert_rmae_regression as mod
    importlib.reload(mod)
    return mod, cluster_stub, sizes_stub


def make_rows(root, *, sizes=(8, 4, 4)):
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    ids = {}
    for split, count in zip(('train', 'valid', 'test'), sizes):
        rows[split], ids[split] = [], []
        for i in range(count):
            sid = f'abc100/{split}_user_{i}/{1000+i}'
            path = root / f'{split}_{i}.txt'
            path.write_text(f'int a{i} = {i};', encoding='utf-8')
            row = {'sample_id': sid, 'user_id': f'{split}_user_{i}',
                   'problem_id': 'abc100_a', 'path': path,
                   'rating': float((100 + (i % 4) * 400) if split == 'train' else (200 + (i % 4) * 500)),
                   'language': 'C++ (GCC 9.2.1)'}
            rows[split].append(row)
            ids[split].append(sid)
    return rows, ids


def test_rmae_ratio_to_train_median(monkeypatch):
    mod, _, _ = load_module(monkeypatch)
    # Baseline constant 100 => |0-100|+|200-100| = 200 => MAE 100
    m = mod.rating_metrics([0, 200], [20, 180], train_median=100)
    assert m['mae'] == pytest.approx(20.)
    assert m['baseline_mae'] == pytest.approx(100.)
    assert m['rmae'] == pytest.approx(.2)
    assert m['rmse'] == pytest.approx(20.)
    same = mod.rating_metrics([0, 200], [100, 100], train_median=100)
    assert same['rmae'] == pytest.approx(1.)
    with pytest.raises(ValueError, match='undefined'):
        mod.rating_metrics([100, 100], [90, 100], train_median=100)
    with pytest.raises(ValueError, match='finite'):
        mod.rating_metrics([1], [np.nan], train_median=0)


def test_rmae_is_the_actual_differentiable_training_loss(monkeypatch):
    mod, _, _ = load_module(monkeypatch)
    # Baseline MAE=100 Rating points, rating_std=200. Standardized errors
    # [0.1, 0.2] -> original-unit errors [20, 40] -> batch RMAE 0.30.
    pred = torch.tensor([0.1, -0.2], dtype=torch.float32, requires_grad=True)
    actual = torch.tensor([0.0, 0.0], dtype=torch.float32)
    objective = mod.RelativeMAELoss(train_rating_std=200, train_baseline_mae=100)
    got = objective(pred, actual)
    assert float(got.detach()) == pytest.approx(0.3)
    got.backward()
    assert pred.grad.tolist() == pytest.approx([1.0, -1.0])
    with pytest.raises(ValueError, match='dimensions'):
        objective(torch.ones(2, 1), torch.ones(2))
    with pytest.raises(ValueError, match='positive'):
        mod.RelativeMAELoss(200, 0)


def test_run_check_and_trainer(monkeypatch, tmp_path):
    mod, cluster, sizes = load_module(monkeypatch)
    project = tmp_path
    (project / 'configs').mkdir()
    cfg_file = project / 'configs' / 'codebert_cpp20000_rmae.yaml'
    cfg = {'data_dir': 'files', 'expected_dataset_id': 'TEST-ID',
           'expected_counts': {'train': 8, 'valid': 4, 'test': 4},
           'seed': 42, 'max_length': 256,
           'training': {'pretrained': 'microsoft/codebert-base', 'epochs': 2,
                        'early_stopping': False, 'batch_size': 4, 'device': 'cpu',
                        'lr': .001, 'weight_decay': .01}}
    cfg_file.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    rows, ids = make_rows(project / 'files')
    ref = {'run_dir': 'C:/fake/study20k', 'dataset_id': 'TEST-ID',
           'ids': ids, 'manifest': cfg_file, 'selection': project / 'selection.json'}
    monkeypatch.setattr(mod, "load_reference", lambda project, n, length, source: ref)
    monkeypatch.setattr(mod, "fetch_records", lambda manifest, ids, data_dir: {
        s: [next(r for r in rows[s] if r['sample_id'] == sid) for sid in ids[s]]
        for s in mod.SPLITS})
    # Dry run reads source IDs and confirms C++, but must not create results.
    assert mod.run(config=cfg_file, check_only=True) is None
    assert not (project / 'outputs').exists()

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            ids = [[ord(ch) % 20 + 1 for ch in text[:24]] for text in texts]
            return {'input_ids': ids, 'attention_mask': [[1]*len(row) for row in ids]}
        def pad(self, tokens, **kwargs):
            maximum = max(len(row['input_ids']) for row in tokens)
            return {key: torch.tensor([item[key] + [0]*(maximum-len(item[key])) for item in tokens])
                    for key in ('input_ids','attention_mask')}
    class FakeTokenizer:
        @staticmethod
        def from_pretrained(*a, **kw): return Tokenizer()
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=12)
            self.embedding = nn.Embedding(40, 12)
        def forward(self, input_ids=None, attention_mask=None):
            return types.SimpleNamespace(last_hidden_state=self.embedding(input_ids))
    class FakeEncoder:
        @staticmethod
        def from_pretrained(*a, **kw): return Encoder()
    hf = types.ModuleType('transformers')
    hf.AutoTokenizer = FakeTokenizer
    hf.AutoModel = FakeEncoder
    hf.get_linear_schedule_with_warmup = lambda opt, **kw: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
    monkeypatch.setitem(sys.modules, 'transformers', hf)

    dest = mod.run(config=cfg_file, output_dir=project / 'outputs' / 'rmae_smoke')
    assert (dest / 'best_model.pt').is_file()
    assert (dest / 'learning_curves.png').is_file()
    assert (dest / 'rating_scatter.png').is_file()
    assert (dest / 'predictions.csv').is_file()
    assert len(pd.read_csv(dest / 'history.csv')) == 2
    assert len(pd.read_csv(dest / 'predictions.csv')) == 4
    metrics = json.loads((dest / 'metrics.json').read_text())
    assert metrics['epochs_completed'] == 2
    assert metrics['test_metrics']['rmae'] > 0
    assert metrics['checkpoint_selection'] == 'minimum Validation RMAE'
    assert metrics['objective'] == 'RMAE of continuous Rating, backpropagated every training batch'
    assert metrics['train_baseline_mae_for_training_loss'] > 0
    hist = pd.read_csv(dest / 'history.csv')
    assert 'train_rmae' in hist.columns
    assert np.allclose(hist.train_loss, hist.train_rmae)
    assert np.allclose(hist.valid_loss, hist.valid_rmae)
    assert json.loads((dest / 'run_info.json').read_text())['training_status'] == 'completed'
    with pytest.raises(FileExistsError, match='must be empty'):
        mod.run(config=cfg_file, output_dir=dest)


def test_non_cpp_and_leakage_rejection(monkeypatch, tmp_path):
    mod, cluster, sizes = load_module(monkeypatch)
    data_dir = tmp_path / 'files'
    rows, ids = make_rows(data_dir)
    cfg = {'max_length': 256, 'expected_dataset_id': 'X',
           'expected_counts': {'train': 8, 'valid': 4, 'test': 4}}
    ref = {'ids': ids, 'dataset_id': 'X', 'manifest': tmp_path / 'source', 'run_dir': 'fake'}
    monkeypatch.setattr(mod, "load_reference", lambda *a: ref)
    monkeypatch.setattr(mod, "fetch_records", lambda *a: rows)
    rows['test'][0]['language'] = 'Python 3'
    with pytest.raises(ValueError, match=r'Non-C\+\+'):
        mod.fetch_fixed_study(tmp_path, cfg)
    rows['test'][0]['language'] = 'C++'
    ids['test'][0] = ids['train'][0].replace('abc100/', 'abc101/')
    with pytest.raises(ValueError, match='crosses'):
        mod.fetch_fixed_study(tmp_path, cfg)
