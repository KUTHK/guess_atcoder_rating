"""Fully offline smoke and leakage-guard tests; no AtCoder files or Tree-sitter download."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src import binary_nonbert as bn


def test_threshold_and_metrics():
    assert bn.rating_labels([{'rating': 399}, {'rating': 400}, {'rating': 1200}]).tolist() == [1, 0, 0]
    with pytest.raises(ValueError):
        bn.rating_labels([{'rating': -1}])
    result = bn.metrics([0, 0, 1, 1], [0, 1, 1, 1], [.1, .9, .8, .7])
    assert result['gray_f1'] == pytest.approx(.8)
    assert result['macro_f1'] == pytest.approx((.8 + 2/3)/2)
    assert result['roc_auc'] is not None


def test_alignment_uses_train_only():
    mapping, matrix = bn.cluster_alignment(np.array([0, 0, 0, 1, 1]),
                                           np.array([1, 1, 1, 0, 0]))
    assert mapping == {0: 1, 1: 0}
    assert matrix.tolist() == [[0, 3], [2, 0]]


def test_ast_representation():
    class Node:
        def __init__(self, kind, children=(), err=False):
            self.type, self.named_children, self.is_named, self.has_error = kind, children, True, err
    class Parser:
        def parse(self, data):
            assert data == b'int main(){}'
            root = Node('translation_unit', (Node('function_definition', (Node('compound_statement'),)),))
            return types.SimpleNamespace(root_node=root)
    text, counts = bn.ast_representations('int main(){}', Parser())
    assert text == 'translation_unit function_definition compound_statement'
    assert counts['node:function_definition'] == 1
    assert counts['max_depth'] == 2


def make_fake_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(bn, 'SIZES', (6, 12, 20))
    config = tmp_path / 'configs' / 'binary_nonbert.yaml'
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump({'data_dir': 'raw', 'expected_heldout': 4,
                                      'max_length': 256, 'seed': 42,
                                      'tfidf': {'min_df': 1, 'max_features': 200},
                                      'trees': 10, 'mlp_epochs': 2}), encoding='utf-8')
    root = tmp_path / 'raw'; root.mkdir()
    lookup = {}; ids = {'train': [], 'valid': [], 'test': []}
    for split, count in [('train', 20), ('valid', 4), ('test', 4)]:
        for i in range(count):
            sid = f'abc100/{split}{i}/123'
            p = root / f'{split}{i}.txt'
            p.write_text(f'int main() {{ int x = {i}; return x + {i%2}; }}', encoding='utf-8')
            ids[split].append(sid)
            lookup[sid] = {'sample_id': sid, 'user_id': f'{split}{i}',
                           'contest_id': 'abc100', 'language': 'C++17',
                           'rating': 180 if i%2 else 900, 'path': p}
    manifest = tmp_path / 'manifest.jsonl'; manifest.write_text('{}\n')
    selection = {n: {'train': ids['train'][:n], 'valid': ids['valid'], 'test': ids['test']}
                 for n in bn.SIZES}
    import types
    fake_size = types.ModuleType('src.cluster_sizes')
    def load_ref(project, n, maxlen, specified):
        return {'ids': selection[n], 'manifest': manifest,
                'run_dir': 'synthetic', 'dataset_id': f'data-{n}'}
    fake_size.load_reference = load_ref
    fake_size.check_paired = lambda refs, require_val_test: True
    fake_cluster = types.ModuleType('src.cluster')
    fake_cluster.code_dir = lambda project, cfg, override: root
    def fetch(man, ids_by_split, data_dir):
        return {split: [lookup[sid] for sid in ids_by_split[split]]
                for split in bn.SPLITS}
    fake_cluster.fetch_records = fetch
    monkeypatch.setitem(sys.modules, 'src.cluster_sizes', fake_size)
    monkeypatch.setitem(sys.modules, 'src.cluster', fake_cluster)
    return config


def test_end_to_end_raw_supervised_cluster_and_resume(tmp_path, monkeypatch):
    config = make_fake_setup(tmp_path, monkeypatch)
    assert bn.run(config, check_only=True) is None
    assert not (tmp_path / 'outputs').exists()
    out = bn.run(config, representations=['raw_tfidf'], methods=['logistic', 'kmeans'],
                 output_dir=tmp_path / 'results')
    table = pd.read_csv(out / 'comparison.csv')
    assert table.shape[0] == 9  # each n: 2 methods + majority
    assert table[table.method == 'kmeans']['test_ari'].notna().all()
    for n in bn.SIZES:
        for method in ('logistic', 'kmeans'):
            dest = out / f'n{n}' / 'raw_tfidf' / method
            assert (dest / 'confusion_matrix.png').is_file()
            assert (dest / 'model.joblib').is_file()
            assert len(pd.read_csv(dest / 'predictions.csv')) == 4
    again = bn.run(config, representations=['raw_tfidf'], methods=['logistic', 'kmeans'],
                   output_dir=out)
    assert again == out and len(pd.read_csv(out / 'comparison.csv')) == 9
    assert (out / 'comparison_test_ari.png').is_file()


def test_end_to_end_ast_and_mlp(tmp_path, monkeypatch):
    config = make_fake_setup(tmp_path, monkeypatch)
    class Node:
        is_named = True
        has_error = False
        def __init__(self, kind, children=()):
            self.type, self.named_children = kind, children
    class Parser:
        def parse(self, code):
            return types.SimpleNamespace(root_node=Node('translation_unit',
                (Node('function_definition', (Node('compound_statement'),)),)))
    monkeypatch.setattr(bn, 'parser_for_cpp', lambda: Parser())
    out = bn.run(config, representations=['ast_stats', 'ast_nodes_tfidf'],
                 methods=['logistic', 'mlp', 'kmeans'], output_dir=tmp_path / 'result_ast')
    table = pd.read_csv(out / 'comparison.csv')
    assert len(table) == 3 + 3*2*3
    assert all((out / f'n{n}' / 'ast_stats' / 'mlp' / 'learning_curves.png').exists()
               for n in bn.SIZES)


def test_reject_non_cpp(tmp_path, monkeypatch):
    config = make_fake_setup(tmp_path, monkeypatch)
    # Replace just the fake backend fetch_records to insert a Python submission.
    backend = sys.modules['src.cluster']
    old = backend.fetch_records
    def invalid(*args):
        values = old(*args)
        values['train'][0] = {**values['train'][0], 'language': 'Python'}
        return values
    monkeypatch.setattr(backend, 'fetch_records', invalid)
    with pytest.raises(ValueError, match=r'Not C\+\+'):
        bn.run(config, check_only=True)
