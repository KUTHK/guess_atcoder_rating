"""Offline end-to-end 3-size raw C++ regression tests (no network/GPU)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src import raw_cpp_sizes_regression as multiple


def fixture_env(tmp_path, monkeypatch, *, bad_heldout=False,
                non_cpp=False, leaking_user=False, bad_labels=False):
    monkeypatch.setattr(multiple, 'SIZES', (12, 18, 24))
    config_dir = tmp_path / 'configs'
    config_dir.mkdir()
    cfg = config_dir / 'raw_cpp_sizes_regression.yaml'
    cfg.write_text(yaml.safe_dump({
        'data_dir': 'data', 'seed': 42, 'max_length': 256,
        'heldout_samples': 8,
        'features': {'max_features': 200, 'min_df': 1, 'svd_components': 6},
        'ridge': {'alpha': 10},
        'random_forest': {'trees': 7, 'min_samples_leaf': 1,
                          'max_features': 1.0, 'n_jobs': 1},
    }), encoding='utf-8')
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    records = {}
    for split, total in (('train', 24), ('valid', 8), ('test', 8)):
        for i in range(total):
            user = f'{split}_user_{i}'
            sid = f'abc100/{user}/{i+10000}'
            code = data_dir / f'{split}_{i}.txt'
            code.write_text('#include <bits/stdc++.h>\n'
                            f'int main() {{ int x = {i}; for(int j=0;j<x;j++) {{ x+=j; }} '
                            f'int y = {i % 4}; cout<< x*y; }}', encoding='utf-8')
            records[sid] = {'sample_id': sid, 'user_id': user, 'path': code,
                            'language': 'C++ (GCC 9.2)', 'problem_id': 'abc100_a',
                            'rating': 100 + (i % 11) * 160 + (i % 3) * 4}
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('faked manifest', encoding='utf-8')
    train_ids = [key for key in records if '/train_' in key]
    valid_ids = [key for key in records if '/valid_' in key]
    test_ids = [key for key in records if '/test_' in key]
    references = {}
    for n in multiple.SIZES:
        ids = {'train': train_ids[:n], 'valid': valid_ids[:], 'test': test_ids[:]}
        references[n] = {'run_dir': str(tmp_path / f'study_{n}'),
                         'manifest': manifest, 'dataset_id': f'data-{n}', 'ids': ids}
    if bad_heldout:
        references[18]['ids']['test'][-1] = train_ids[-1]
    if leaking_user:
        references[18]['ids']['test'][0] = 'abc111/train_user_0/998'
    if non_cpp:
        records[test_ids[0]]['language'] = 'Python 3.11'
    if bad_labels:
        # Different rating for same ID in a different manifest: mock fetch_records
        # may clone records, so implement in stub below.
        pass

    stub_cluster = types.ModuleType('src.cluster')
    stub_cluster.code_dir = lambda project, config, override=None: Path(override or data_dir)

    def fetch_records(manifest_file, selected, root):
        groups = {s: [copy.copy(records[sid]) for sid in selected[s]] for s in multiple.SPLITS}
        if bad_labels and len(selected['train']) == 18:
            groups['test'][0]['rating'] += 1
        return groups

    stub_cluster.fetch_records = fetch_records
    stub_sizes = types.ModuleType('src.cluster_sizes')
    stub_sizes.load_reference = lambda project, n, maxlen, explicit=None: references[n]
    monkeypatch.setitem(sys.modules, 'src.cluster', stub_cluster)
    monkeypatch.setitem(sys.modules, 'src.cluster_sizes', stub_sizes)
    return cfg, references, records


def test_full_six_models_and_resume(tmp_path, monkeypatch):
    config, refs, _ = fixture_env(tmp_path, monkeypatch)
    assert multiple.run(config=config, check_only=True) is None
    assert not (tmp_path / 'outputs').exists()
    output = tmp_path / 'out'
    assert multiple.run(config=config, output_dir=output) == output
    frame = pd.read_csv(output / 'comparison.csv')
    assert set(frame['model']) == {'ridge', 'random_forest', 'mean_baseline', 'median_baseline'}
    assert len(frame) == 12
    assert set(frame['train_size']) == {12, 18, 24}
    assert (output / 'comparison_test_mae.png').is_file()
    assert (output / 'comparison_test_rmse.png').is_file()
    assert (output / 'comparison_test_spearman.png').is_file()
    for n in multiple.SIZES:
        for name in multiple.METHODS:
            where = output / f'n{n}' / name
            assert (where / 'best_model.joblib').exists()
            assert (where / 'rating_scatter.png').stat().st_size > 1000
            assert (where / 'metrics.json').exists()
            result = pd.read_csv(where / 'predictions.csv')
            assert result['sample_id'].tolist() == refs[n]['ids']['test']
            assert np.isfinite(result['predicted_rating']).all()
            meta = json.loads((where / 'metrics.json').read_text())
            assert meta['train_size'] == n
            assert meta['dataset_id'] == f'data-{n}'
    assert multiple.run(config=config, output_dir=output) == output
    assert len(pd.read_csv(output / 'comparison.csv')) == 12


def test_only_random_forest_and_then_ridge(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch)
    output = tmp_path / 'out'
    multiple.run(config=config, methods=['random_forest'], output_dir=output)
    assert not (output / 'n12' / 'ridge').exists()
    assert (output / 'n12' / 'random_forest' / 'metrics.json').exists()
    multiple.run(config=config, methods=['ridge'], output_dir=output)
    df = pd.read_csv(output / 'comparison.csv')
    assert len(df) == 12


def test_heldout_ids_must_match(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch, bad_heldout=True)
    with pytest.raises(ValueError, match='sample IDs differ'):
        multiple.run(config=config, check_only=True)


def test_cpp_only(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch, non_cpp=True)
    with pytest.raises(ValueError, match='non-C\\+\\+'):
        multiple.run(config=config, check_only=True)


def test_labels_equal_across_studies(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch, bad_labels=True)
    with pytest.raises(ValueError, match='rating label changed'):
        multiple.run(config=config, check_only=True)


def test_user_split_disjoint(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch, leaking_user=True)
    with pytest.raises(ValueError, match='present in train and test'):
        multiple.run(config=config, check_only=True)


def test_config_guard(tmp_path, monkeypatch):
    config, _, _ = fixture_env(tmp_path, monkeypatch)
    output = tmp_path / 'out'
    multiple.run(config=config, methods=['ridge'], output_dir=output)
    opts = yaml.safe_load(config.read_text())
    opts['ridge']['alpha'] = 5
    config.write_text(yaml.safe_dump(opts))
    with pytest.raises(ValueError, match='Existing --output-dir'):
        multiple.run(config=config, methods=['ridge'], output_dir=output)


def test_dataset_first_default_and_resume(tmp_path, monkeypatch):
    from src.common.studies import study_path
    from src.experiment_index import collect
    from tools.plots.plot_cpp_regression_raw_vs_ast import DatasetSource, metric_pattern

    config, _, _ = fixture_env(tmp_path, monkeypatch)
    output = multiple.run(config=config, methods=["ridge"])
    assert output.parent.name == "raw_cpp_sizes_regression"
    assert len(collect(tmp_path / "outputs")) == 3
    with DatasetSource(tmp_path) as source:
        for n in multiple.SIZES:
            run = study_path(output, f"n{n}/ridge")
            assert run.parts[-5:-1] == ("regression", "tfidf_svd", "ridge", "native")
            key = source.select(metric_pattern(n, "Ridge", "raw"))
            assert source.mapping[key] == run / "metrics.json"
    monkeypatch.setattr(multiple.base, "fit_one", lambda *a: pytest.fail("unexpected refit"))
    assert multiple.run(config=config, methods=["ridge"], output_dir=output) == output
