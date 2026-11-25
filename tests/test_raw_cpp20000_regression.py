"""Standalone, network-free tests for raw C++20k code rating regression."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src import raw_cpp20000_regression as reg


def test_mae_rmse_spearman_and_baseline():
    m = reg.metrics([100, 300], [150, 250], train_median=200)
    assert m["mae"] == pytest.approx(50)
    assert m["rmse"] == pytest.approx(50)
    assert m["rmae"] == pytest.approx(.5)
    assert m["spearman"] == pytest.approx(1)
    constant = reg.metrics([100, 100], [130, 130], train_median=100)
    assert constant['rmae'] is None and constant['spearman'] is None
    with pytest.raises(ValueError, match="finite"):
        reg.metrics([3], [np.nan], 1)


def make_environment(tmp_path, monkeypatch, invalid_language=False, crossing_user=False):
    configs = tmp_path / 'configs'
    configs.mkdir()
    cfg = configs / 'raw_cpp20000_regression.yaml'
    cfg.write_text(yaml.safe_dump({
        'data_dir': 'sample_sources', 'seed': 42, 'max_length': 256,
        'expected_dataset_id': 'test-20k',
        'expected_counts': {'train': 36, 'valid': 8, 'test': 8},
        'features': {'max_features': 120, 'min_df': 2, 'svd_components': 12},
        'ridge': {'alpha': 10.0},
        'mlp': {'epochs': 3, 'batch_size': 16, 'hidden_layers': [12, 8],
                'learning_rate': .004, 'alpha': .0001},
        'random_forest': {'trees': 8, 'min_samples_leaf': 2, 'n_jobs': 1, 'max_features': 1.0},
    }), encoding='utf-8')
    root = tmp_path / 'sample_sources'
    root.mkdir()
    selection = {}
    source_records = {}
    for split, num in [('train', 36), ('valid', 8), ('test', 8)]:
        selection[split] = []
        source_records[split] = []
        for i in range(num):
            user = f'{split}_user_{i}'
            sid = f'abc100/{user}/100{i}'
            if crossing_user and split == 'test' and i == 0:
                sid = f'abc101/train_user_0/99{i}'
                user = 'train_user_0'
            path = root / f'{split}_{i}.txt'
            term = ['loop', 'map', 'vector', 'sort', 'array', 'stack', 'tree', 'input'][i % 8]
            level = (i * 5 + (0 if split == 'train' else 2)) % 11
            source = ('#include <bits/stdc++.h>\nusing namespace std;\n'
                      f'int main() {{ int {term} = {level}; int total = 0;'
                      f'for(int k=0;k<{term};k++) total += k; cout << total; }}\n')
            path.write_text(source, encoding='utf-8')
            selection[split].append(sid)
            source_records[split].append({'sample_id':sid, 'user_id':user,
                                           'problem_id':'abc100_a', 'path':path,
                                           'rating':float(200 + level * 140),
                                           'language': 'Python 3' if invalid_language and split == 'test' and i == 0
                                                       else 'C++ (GCC 9.2)'})
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('test')
    reference = {'dataset_id': 'test-20k', 'run_dir':'prior test run',
                 'manifest':manifest, 'ids':selection}
    cluster = types.ModuleType('src.cluster')
    cluster.code_dir = lambda project, config, override=None: Path(override or root)
    cluster.fetch_records = lambda manifest, ids, data: {
        split: [next(row for row in source_records[split]
                     if row['sample_id'] == sid) for sid in ids[split]]
        for split in reg.SPLITS}
    cluster_sizes = types.ModuleType('src.cluster_sizes')
    cluster_sizes.load_reference = lambda project, n, maxlen, folder=None: reference
    monkeypatch.setitem(sys.modules, 'src.cluster', cluster)
    monkeypatch.setitem(sys.modules, 'src.cluster_sizes', cluster_sizes)
    return cfg, reference, source_records


def test_full_pipeline_all_methods_and_cache(tmp_path, monkeypatch):
    cfg, ref, records = make_environment(tmp_path, monkeypatch)
    # Check-only must not create output or new splits.
    assert reg.run(config=cfg, check_only=True) is None
    assert not (tmp_path/'outputs').exists()
    out = reg.run(config=cfg, output_dir=tmp_path/'outputs'/'test-raw')
    assert out.is_dir()
    df = pd.read_csv(out/'comparison.csv')
    assert set(df.model) == {*reg.METHODS, 'mean_baseline', 'median_baseline'}
    assert df['test_mae'].notna().all()
    for method in reg.METHODS:
        dest = out / method
        assert (dest/'best_model.joblib').is_file()
        assert (dest/'rating_scatter.png').stat().st_size > 2000
        frame = pd.read_csv(dest/'predictions.csv')
        assert frame.sample_id.tolist() == ref['ids']['test']
        assert len(frame) == 8
        assert np.all(np.isfinite(frame['predicted_rating']))
        score = json.loads((dest/'metrics.json').read_text())
        assert score['train_size'] == 36
        assert score['dataset_id'] == 'test-20k'
    mlp = json.loads((out/'mlp'/'metrics.json').read_text())
    assert mlp['fitted_epochs'] == 3
    assert mlp['best_epoch'] in (1, 2, 3)
    assert len(pd.read_csv(out/'mlp'/'history.csv')) == 3
    assert (out/'mlp'/'learning_curves.png').is_file()
    assert (out/'comparison_mae.png').is_file()
    # Completed model results and train-fitted feature arrays are reused.
    assert reg.run(config=cfg, output_dir=out) == out
    assert len(pd.read_csv(out/'comparison.csv')) == 5
    with pytest.raises(ValueError, match='output data/config differ'):
        cfg_dict = yaml.safe_load(cfg.read_text())
        cfg_dict['features']['max_features'] = 80
        cfg.write_text(yaml.safe_dump(cfg_dict))
        reg.run(config=cfg, output_dir=out)


def test_splits_must_remain_user_disjoint(tmp_path, monkeypatch):
    cfg, ref, records = make_environment(tmp_path, monkeypatch, crossing_user=True)
    with pytest.raises(ValueError, match='User .* appears'):
        reg.run(config=cfg, check_only=True)


def test_cpp_only_validation(tmp_path, monkeypatch):
    cfg, ref, records = make_environment(tmp_path, monkeypatch, invalid_language=True)
    with pytest.raises(ValueError, match=r'Non-C\+\+'):
        reg.run(config=cfg, check_only=True)


def test_fixed_dataset_id_guard(tmp_path, monkeypatch):
    cfg, ref, records = make_environment(tmp_path, monkeypatch)
    ref['dataset_id'] = 'DIFFERENT-DATA'
    with pytest.raises(ValueError, match='Dataset ID mismatch'):
        reg.run(config=cfg, check_only=True)


def test_train_only_feature_extraction(tmp_path, monkeypatch):
    cfg_path, ref, records = make_environment(tmp_path, monkeypatch)
    cfg = yaml.safe_load(cfg_path.read_text())
    # Inject a token present only in Test; must be unknown to TF-IDF fit.
    records['test'][0]['path'].write_text('unseentestword unseentestword unseentestword')
    xs, pipeline = reg.prepare_features(records, cfg)
    assert 'unseentestword' not in pipeline['tfidf'].vocabulary_
    assert xs['train'].shape == (36, 12)
    assert xs['valid'].shape == (8, 12)
    assert xs['test'].shape == (8, 12)
