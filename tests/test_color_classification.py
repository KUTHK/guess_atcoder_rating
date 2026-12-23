"""Regression tests; no pretrained weights / network required."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.classify_colors import (COLORS, color_ids, scores, draw_confusion,
                                 validate_selection, train_suite, main)


def make_reference(tmp_path):
    project = tmp_path
    (project / 'configs').mkdir()
    root = project / 'raw'
    rows = []
    ids = {'train': [], 'valid': [], 'test': []}
    for i in range(80):
        user = f'usr{i:03d}'
        contest = 'abc100' if i < 40 else 'abc101'
        sid = str(1000 + i)
        p = root / contest / user / f'{sid}.txt'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x = %s\nprint(x)\n' % (i % 10), encoding='utf-8')
        p.with_suffix('.json').write_text(json.dumps({'language': 'Python (3.11)'}), encoding='utf-8')
        split = 'train' if i < 48 else 'valid' if i < 64 else 'test'
        ids[split].append(f'{contest}/{user}/{sid}')
        rows.append((contest, user, sid, float((i % 8) * 400 + 150)))
    manifest = project / 'manifest.jsonl'
    with manifest.open('w', encoding='utf-8') as f:
        f.write(json.dumps({'_meta': {'version': 1}}) + '\n')
        for contest in ('abc100', 'abc101'):
            users = {u: [rating, [sid]] for c, u, sid, rating in rows if c == contest}
            f.write(json.dumps({'c': contest, 'u': users}) + '\n')
    selection = project / 'selection.json'
    selection.write_text(json.dumps(ids), encoding='utf-8')
    run = project / 'outputs' / 'mixed_ast__codebert_raw' / 'run_1'
    run.mkdir(parents=True)
    (run / 'run_info.json').write_text(json.dumps({
        'status': 'completed', 'manifest': str(manifest),
        'sample_ids_file': str(selection), 'dataset_id': 'same-data-id'}))
    cfg = project / 'configs' / 'color_classification.yaml'
    cfg.write_text(yaml.safe_dump({'reference_experiment': 'mixed_ast__codebert_raw',
                                   'data_dir': 'raw', 'seed': 42,
                                   'tfidf': {'max_features': 30, 'svd_components': 3},
                                   'training': {'ast_mlp': {'epochs': 3, 'batch_size': 8}}}),
                   encoding='utf-8')
    return cfg, run


def test_rating_boundary_and_clipping():
    assert color_ids([0, 399, 400, 799, 800, 1199, 1200, 2799, 2800, 5000]).tolist() == [0, 0, 1, 1, 2, 2, 3, 6, 7, 7]
    with pytest.raises(ValueError):
        color_ids([-1])
    with pytest.raises(ValueError):
        color_ids([float('nan')])


def test_score_macro_f1_includes_all_8_colors():
    actual = np.array([0, 1, 0, 1])
    pred = np.array([0, 1, 0, 1])
    result = scores(actual, pred)
    assert result['accuracy'] == pytest.approx(1)
    assert result['macro_f1'] == pytest.approx(0.25)
    assert result['weighted_f1'] == pytest.approx(1)


def test_confusion_correct_axis_and_normalization(tmp_path):
    labels = np.array([0, 0, 1, 1, 7])
    preds = np.array([1, 1, 1, 1, 7])
    matrix = draw_confusion(tmp_path, labels, preds, 'Demo')
    assert matrix.shape == (8, 8)
    assert matrix[0, 1] == 2 and matrix[1, 1] == 2
    percent = pd.read_csv(tmp_path / 'confusion_matrix_row_pct.csv').iloc[:,1:].to_numpy()
    assert percent[0, 1] == pytest.approx(100)
    assert percent[2].sum() == pytest.approx(0)
    assert (tmp_path / 'confusion_matrix.png').stat().st_size > 3000


def test_existing_selection_check_and_tfidf_classification(tmp_path):
    cfg, run = make_reference(tmp_path)
    assert main(['--config', str(cfg), '--check-only']) is None
    assert not (tmp_path / 'outputs' / 'color_classification').exists()
    result = main(['--config', str(cfg), '--models', 'majority', 'tfidf_logreg'])
    assert (result / 'comparison.csv').is_file()
    df = pd.read_csv(result / 'comparison.csv')
    assert len(df) == 2
    assert set(df['dataset_id']) == {'same-data-id'}
    for name in ('majority', 'tfidf_logreg'):
        from src.common.studies import study_path
        where = study_path(result, name)
        assert where.parts[-5] == "classification_8color"
        assert where.parts[-3:-1] == (name, "native")
        assert (where / 'confusion_matrix.png').is_file()
        assert (where / 'classification_report.json').is_file()
        prediction = pd.read_csv(where / 'predictions.csv')
        assert len(prediction) == 16
        assert set(prediction['true_color']) == set(COLORS)
    recorded = json.loads((result / 'run_info.json').read_text())
    assert recorded['type'] == 'supervised_eight_class_classification'


def test_ast_mlp_is_fixed_epochs(tmp_path, monkeypatch):
    import src.classify_colors as module
    cfg, run = make_reference(tmp_path)
    from src.cluster import fetch_records
    ids = json.loads((tmp_path / 'selection.json').read_text())
    groups = fetch_records(tmp_path / 'manifest.jsonl', ids, tmp_path / 'raw')
    def mock_ast(groups, cfg, seed):
        return ({split: np.array([[i % 8, i // 8, (i % 4)**2] for i, _ in enumerate(groups[split])], dtype=float)
                 for split in ('train', 'valid', 'test')}, {'mock': True})
    monkeypatch.setattr(module, 'ast_embeddings', mock_ast)
    output = tmp_path / 'cls_output'
    output.mkdir()
    train_suite(groups, output, {'training': {'ast_mlp': {'epochs': 3, 'batch_size': 8}}},
                ('ast_mlp',), 42, {'dataset_id': 'same-data-id'})
    where = output / 'ast_mlp'
    assert len(list((where / 'checkpoints').glob('epoch_*.joblib'))) == 3
    assert len(pd.read_csv(where / 'history.csv')) == 3
    assert (where / 'learning_curves.png').is_file()
    assert (where / 'confusion_matrix.png').is_file()


def test_user_leakage_is_rejected():
    ids = {"train": ["a"], "valid": ["b"], "test": ["c"]}
    groups = {key: [{'sample_id': ids[key][0], 'user_id': 'same'}] for key in ids}
    with pytest.raises(ValueError, match='User leakage'):
        validate_selection(groups, ids)


def test_explicit_manifest_and_selection(tmp_path):
    cfg, _ = make_reference(tmp_path)
    out = main(['--config', str(cfg), '--manifest', str(tmp_path / 'manifest.jsonl'),
                '--selection', str(tmp_path / 'selection.json'), '--check-only'])
    assert out is None


def test_ast_logistic_and_random_forest(tmp_path, monkeypatch):
    import src.classify_colors as module
    cfg, _ = make_reference(tmp_path)
    from src.cluster import fetch_records
    ids = json.loads((tmp_path / 'selection.json').read_text())
    groups = fetch_records(tmp_path / 'manifest.jsonl', ids, tmp_path / 'raw')

    def fake_ast(groups, cfg, seed):
        return ({split: np.array([[i % 8, i // 8, np.sin(i)] for i in range(len(groups[split]))], dtype=float)
                 for split in ('train', 'valid', 'test')}, {'fake': True})
    monkeypatch.setattr(module, 'ast_embeddings', fake_ast)
    output = tmp_path / 'cls_out_ast'
    output.mkdir()
    train_suite(groups, output, {'training': {'ast_random_forest': {'trees': 10}}},
                ('ast_logreg', 'ast_random_forest'), 42, {'dataset_id': 'x'})
    assert pd.read_csv(output / 'comparison.csv').shape[0] == 2
    assert (output / 'ast_logreg' / 'confusion_matrix.png').exists()
    assert (output / 'ast_random_forest' / 'metrics.json').exists()


@pytest.mark.parametrize("loss", ["cross_entropy", "focal"])
def test_transformer_direct_8class_training_without_pretrained_download(tmp_path, monkeypatch, loss):
    """Use fake HF models to exercise the real two-epoch Torch training loop."""
    import sys
    import types
    import torch
    from torch import nn
    from src.classify_colors import save_history, plot_history, scores, save_model_info
    from src.models.color_classification.transformer import train_transformer

    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            seq = [[ord(char) % 50 + 1 for char in text[:10]] for text in texts]
            return {'input_ids': seq, 'attention_mask': [[1]*len(s) for s in seq]}
        def pad(self, tokens, **kwargs):
            length = max(len(t['input_ids']) for t in tokens)
            ids = [t['input_ids'] + [0]*(length-len(t['input_ids'])) for t in tokens]
            mask = [t['attention_mask'] + [0]*(length-len(t['attention_mask'])) for t in tokens]
            return {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(mask)}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_): return FakeTokenizer()

    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=12)
            self.emb = nn.Embedding(55, 12)
        def forward(self, input_ids=None, attention_mask=None):
            return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(_): return FakeEncoder()

    fake = types.ModuleType('transformers')
    fake.AutoModel = FakeAutoModel
    fake.AutoTokenizer = FakeAutoTokenizer
    fake.get_linear_schedule_with_warmup = lambda opt, **kwargs: torch.optim.lr_scheduler.LambdaLR(opt, lambda _:1.0)
    monkeypatch.setitem(sys.modules, 'transformers', fake)
    groups = {}
    for split, count in [('train', 12), ('valid', 4), ('test', 4)]:
        rows = []
        for i in range(count):
            path = tmp_path / f'{split}_{i}.txt'
            path.write_text(f'print({i})', encoding='utf-8')
            rows.append({'rating': 150 if i%2 == 0 else 650, 'path': path})
        groups[split] = rows
    out = tmp_path / 'torch_run'
    out.mkdir()
    helpers = {'score': scores, 'plot_history': plot_history,
               'save_history': save_history, 'save_model_info': save_model_info}
    predictions = train_transformer('bert', groups, out,
                                    {'epochs': 2, 'batch_size': 4, 'max_length': 16, 'loss': loss,
                                     'pretrained': 'fake-test-model'}, 42, helpers)
    assert len(predictions) == 4
    assert len(list((out / 'checkpoints').glob('epoch_*.pt'))) == 2
    assert len(pd.read_csv(out / 'history.csv')) == 2
    assert (out / 'learning_curves.png').exists()
    info = json.loads((out / 'model_info.json').read_text())
    assert info["loss"] == loss
    if loss == "focal":
        assert info["loss_config"]["gamma"] == 2.0
    assert info['trained_epochs'] == 2 and info['early_stopping'] is False


def test_latest_prepared_matches_dataset_fingerprint(tmp_path):
    from src.classify_colors import latest_prepared_reference
    cfg, _ = make_reference(tmp_path)
    manifest = tmp_path / 'manifest.jsonl'
    selection_src = tmp_path / 'selection.json'
    split_path = tmp_path / 'artifacts' / 'splits' / 'split.json'
    split_path.parent.mkdir(parents=True)
    digest = lambda p: __import__('hashlib').sha256(p.read_bytes()).hexdigest()
    split_path.write_text(json.dumps({'manifest_sha256': digest(manifest)}))
    (tmp_path / 'artifacts' / 'latest_manifest.txt').write_text(str(manifest))
    (tmp_path / 'artifacts' / 'latest_split.txt').write_text(str(split_path))
    records = {}
    for line in manifest.read_text().splitlines():
        obj = json.loads(line)
        if 'c' not in obj:
            continue
        for user, (rating, subs) in obj['u'].items():
            for sub in subs:
                records[f"{obj['c']}/{user}/{sub}"] = rating
    ids = json.loads(selection_src.read_text())
    sample_hashes = {}
    for split in ('train', 'valid', 'test'):
        from hashlib import sha256
        h = sha256()
        for sid in sorted(ids[split]):
            h.update(json.dumps([sid, records[sid]], ensure_ascii=False,
                                separators=(',', ':')).encode())
            h.update(b'\n')
        sample_hashes[split] = h.hexdigest()
    from hashlib import sha256
    dataset_id = sha256(json.dumps({'manifest': digest(manifest),
                                    'split': digest(split_path),
                                    'samples': sample_hashes}, sort_keys=True).encode()).hexdigest()
    halfday = tmp_path / 'artifacts' / 'halfday'
    halfday.mkdir()
    (halfday / f'mixed_ast_{dataset_id[:16]}.json').write_bytes(selection_src.read_bytes())
    m, selection, info, reference = latest_prepared_reference(tmp_path)
    assert m == manifest
    assert info['dataset_id'] == dataset_id
    assert reference is None
    assert main(['--config', str(cfg), '--latest-prepared', '--check-only']) is None
