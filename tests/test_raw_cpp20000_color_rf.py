"""Fast network-free checks of raw-C++ RandomForest 8-color classification."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import raw_cpp20000_color_rf as runner


def test_color_bins_boundaries():
    r = [0, 1, 399, 400, 799, 800, 1199, 1200, 1599, 1600,
         1999, 2000, 2399, 2400, 2799, 2800, 3129, 9999]
    assert [runner.color_label(i) for i in r] == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4,
                                                  4, 5, 5, 6, 6, 7, 7, 7]
    with pytest.raises(ValueError):
        runner.color_label(float('nan'))
    with pytest.raises(ValueError):
        runner.color_label(-5)


def test_metrics_eight_classes_missing_red():
    true = [0, 1, 2, 3, 4, 5, 6]
    pred = [0, 1, 2, 3, 4, 5, 6]
    metrics = runner.scores(true, pred)
    assert metrics['accuracy'] == 1
    assert metrics['macro_f1_all8'] == pytest.approx(7/8)
    assert metrics['macro_f1_observed'] == 1
    assert metrics['per_color']['Red']['support'] == 0
    assert metrics['color_mae'] == 0
    assert metrics['within_one_color'] == 1


def test_matrix_saves_csv_and_figure(tmp_path):
    y = np.array([0, 1, 2, 3, 4, 5, 6, 0])
    pred = np.array([1, 1, 2, 3, 4, 5, 6, 0])
    runner.save_confusion(tmp_path, y, pred, 'test RF')
    matrix = pd.read_csv(tmp_path / 'confusion_matrix.csv').iloc[:, 1:].to_numpy()
    assert matrix.shape == (8, 8)
    assert matrix.sum() == 8
    assert matrix[0, 1] == 1
    assert (tmp_path / 'confusion_matrix.png').stat().st_size > 1000
    normal = pd.read_csv(tmp_path / 'confusion_matrix_row_pct.csv').iloc[:, 1:].to_numpy()
    assert np.all(normal[-1] == 0)


def build_samples(tmp_path):
    path = tmp_path / 'configs' / 'raw_cpp20000_color_rf.yaml'
    path.parent.mkdir()
    config = {
        'expected_dataset_id': 'demo_id',
        'data_dir': 'raw_data', 'seed': 1,
        'expected_counts': {'train': 32, 'valid': 8, 'test': 8},
        'tfidf': {'max_features': 120, 'min_df': 1, 'svd_components': 6},
        'random_forest': {'n_estimators': 12, 'min_samples_leaf': 1,
                          'max_features': 1.0, 'n_jobs': 1, 'class_weight': 'balanced_subsample'},
    }
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    groups = {}
    for split, count in [('train', 32), ('valid', 8), ('test', 8)]:
        rows = []
        for i in range(count):
            name = f'{split}_{i}'
            file = tmp_path / 'raw_data' / f'{name}.txt'
            file.parent.mkdir(exist_ok=True)
            file.write_text(
                f'#include <bits/stdc++.h>\nint main() {{ int variable{i} = {i}; '
                f'for (int loop = 0; loop < variable{i}; ++loop) '
                f'{{ variable{i} = variable{i} + loop; }} return variable{i}; }}\n',
                encoding='utf-8')
            rows.append({'sample_id': f'abc100/{name}/{100 + i}',
                         'user_id': name, 'rating': float(i % 8 * 400 + 50),
                         'language': 'C++ (GCC 9.2)', 'path': file})
        groups[split] = rows
    return path, groups


def test_full_training_output_and_check_only(tmp_path, monkeypatch):
    path, groups = build_samples(tmp_path)
    fake_ref = {
        'dataset_id': 'demo_id', 'source_run': str(tmp_path / 'study_cpp_n20000_L256__codebert_raw'),
        'manifest': str(tmp_path / 'artifact_manifest.jsonl'), 'manifest_sha256': 'some_hash',
        'selection_sha256': {s: str(len(groups[s])) for s in runner.SPLITS},
        'sample_counts': {s: len(groups[s]) for s in runner.SPLITS},
        'raw_root': str(tmp_path / 'raw_data'),
    }
    monkeypatch.setattr(runner, 'load_cpp20k', lambda *args, **kwargs: (groups, fake_ref))
    assert runner.run(config=path, check_only=True) is None
    assert not (tmp_path / 'outputs').exists()
    result = runner.run(config=path, output_dir=tmp_path / 'result')
    table = pd.read_csv(result / 'comparison.csv')
    assert len(table) == 4  # 2 evaluation splits × 2 supervised predictors
    assert set(table['model']) == {'random_forest', 'majority'}
    assert set(table['split']) == {'valid', 'test'}
    assert (result / 'random_forest.joblib').is_file()
    assert (result / 'raw_feature_pipeline.joblib').is_file()
    assert (result / 'test' / 'random_forest' / 'confusion_matrix.png').is_file()
    test_preds = pd.read_csv(result / 'test' / 'random_forest' / 'predictions.csv')
    assert len(test_preds) == 8
    assert test_preds['predicted_color'].between(0, 7).all()
    assert test_preds['sample_id'].tolist() == [r['sample_id'] for r in groups['test']]
    assert json.loads((result / 'run_info.json').read_text())['model'] == 'RandomForestClassifier'
    with pytest.raises(FileExistsError):
        runner.run(config=path, output_dir=result)


def test_train_only_features(monkeypatch, tmp_path):
    path, groups = build_samples(tmp_path)
    for r in groups['test']:
        r['path'].write_text('nonseenunique testonly tokenabc', encoding='utf-8')
    config = yaml.safe_load(path.read_text())
    _, artifacts = runner.extract_features(groups, config)
    vocabulary = artifacts['tfidf'].vocabulary_
    assert 'testonly' not in vocabulary
    assert artifacts['fit_split'] == 'train'
    assert artifacts['actual_svd_components'] == 6


def test_cpp_validation_error(monkeypatch, tmp_path):
    path, groups = build_samples(tmp_path)
    cluster_sizes = types.ModuleType("src.cluster_sizes")
    cluster = types.ModuleType("src.cluster")
    monkeypatch.setitem(sys.modules, "src.cluster_sizes", cluster_sizes)
    monkeypatch.setitem(sys.modules, "src.cluster", cluster)
    selection = {split: [r['sample_id'] for r in rows] for split, rows in groups.items()}
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('manifest\n', encoding='utf-8')
    cfg = yaml.safe_load(path.read_text())
    monkeypatch.setattr(cluster_sizes, 'load_reference', lambda *a: {
        'ids': selection, 'dataset_id': 'demo_id', 'manifest': manifest, 'run_dir': 'example'}, raising=False)
    monkeypatch.setattr(cluster, 'code_dir', lambda *a: tmp_path, raising=False)
    monkeypatch.setattr(cluster, 'fetch_records', lambda *a: groups, raising=False)
    _, info = runner.load_cpp20k(tmp_path, cfg)
    assert info['sample_counts']['train'] == 32
    groups['test'][0]['language'] = 'Python 3.11'
    with pytest.raises(ValueError, match=r'Non-C\+\+'):
        runner.load_cpp20k(tmp_path, cfg)
