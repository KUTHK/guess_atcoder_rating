"""Small offline regression tests: no downloads, no GPU, no AtCoder data needed."""
import json
from pathlib import Path
import sys
import types

from src.common.dataset import Sample
from src.common.sample_filter import sample_fingerprints
from src import language_size_study as study


def mk_samples(tmp_path, counts=(8, 4, 4), language='C++17 (GCC 9.2.1)'):
    root = tmp_path / 'data'
    result = {}
    for split, count in zip(study.SPLITS, counts):
        result[split] = []
        for idx in range(count):
            user = f'{split}_{idx}'
            path = root / 'abc050' / user / '1.txt'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('int main() {return 0;}\n' * (idx + 1), encoding='utf-8')
            result[split].append(Sample('abc050', user, '1', idx + 400,
                                        path, 'abc050_a', language))
    return result, root


def test_sizes_share_validation_and_test_and_nest_training(tmp_path):
    full, _ = mk_samples(tmp_path)
    sizes = list(study.grouped_sizes('cpp', full, [2, 5, 8, 9], 4, 4))
    assert [n for n, _ in sizes] == [2, 5, 8]
    assert [s.sample_id for s in sizes[0][1]['train']] == [
        s.sample_id for s in sizes[-1][1]['train'][:2]]
    assert sample_fingerprints(sizes[0][1])['test'] == sample_fingerprints(sizes[-1][1])['test']
    assert sample_fingerprints(sizes[0][1])['valid'] == sample_fingerprints(sizes[-1][1])['valid']
    assert study.dataset_identity('m', 's', sizes[0][1]) != study.dataset_identity('m', 's', sizes[-1][1])


def test_cache_preserves_sample_order_and_metadata(tmp_path):
    full, root = mk_samples(tmp_path)
    file = tmp_path / 'pool.json'
    meta = {'manifest_sha': 'sha', 'split_sha': 'other', 'seed': 42, 'factor': 12}
    study.save_cached_groups(file, full, meta=meta)
    loaded = study.load_cached_groups(file, root)
    assert [x.sample_id for x in loaded['train']] == [x.sample_id for x in full['train']]
    assert all(s.detected_language().startswith('C++') for s in loaded['train'])
    assert json.loads(file.read_text(encoding='utf-8'))['_meta'] == meta


def test_reuse_larger_pool_without_rescanning(tmp_path, monkeypatch):
    full, data_dir = mk_samples(tmp_path)
    artifacts = tmp_path / 'artifacts'
    cache = artifacts / 'language_size_study' / 'pool_cpp_existing.json'
    study.save_cached_groups(cache, full, meta={
        'manifest_sha': 'a', 'split_sha': 'b', 'seed': 42, 'factor': 12,
    })
    def should_not_scan(*args, **kwargs):
        raise AssertionError('Should reuse cached pool without manifest scan')
    monkeypatch.setattr(study, 'candidate_pools', should_not_scan)
    groups = study.build_language_groups(tmp_path / 'manifest.jsonl', {}, 'a', 'b',
                                          data_dir, artifacts, ['cpp'], {
        'train_sizes': [2, 4], 'caps': {'valid': 3, 'test': 3},
        'candidate_factor': 12, 'selection_seed': 42,
    })
    assert len(groups['cpp']['train']) == 8


def test_split_leakage_check(tmp_path):
    full, _ = mk_samples(tmp_path)
    split = {name: [s.user for s in arr] for name, arr in full.items()}
    study.verify_groups(full, split)
    split['test'].remove(full['test'][0].user)
    try:
        study.verify_groups(full, split)
    except ValueError as e:
        assert 'leakage' in str(e)
    else:
        raise AssertionError('Expected split verification to fail')


def test_manifest_discovery_uses_exact_range_and_hash(tmp_path):
    artifacts = tmp_path / 'artifacts'
    artifacts.mkdir()
    (artifacts / 'splits').mkdir()
    def save_manifest(path, contests):
        path.write_text(json.dumps({'_meta': {'version': 1}}) + '\n' +
                        ''.join(json.dumps({'c': x, 'u': {}}) + '\n' for x in contests),
                        encoding='utf-8')
    stale = artifacts / 'manifest_stale.jsonl'
    good = artifacts / 'manifest_100.jsonl'
    save_manifest(stale, ['abc100'])
    save_manifest(good, [f'abc{i:03d}' for i in range(50, 150)])
    split = artifacts / 'splits' / 'manifest_100_seed42.json'
    split.write_text(json.dumps({'manifest_sha256': study.digest(good),
                                 'train': [], 'valid': [], 'test': []}), encoding='utf-8')
    actual = study.select_manifest_pair(artifacts, 50, 149)
    assert actual[0] == good
    assert actual[1] == split


def test_token_lengths_include_special_tokens_and_true_truncation(tmp_path, monkeypatch):
    full, _ = mk_samples(tmp_path, (3, 1, 1))
    class DummyTokenizer:
        def __call__(self, texts, **kwargs):
            assert kwargs['truncation'] is False
            return {'input_ids': [[1] * (len(t) + 2) for t in texts]}
    class DummyAutoTokenizer:
        @staticmethod
        def from_pretrained(name, use_fast=True):
            return DummyTokenizer()
    monkeypatch.setitem(sys.modules, 'transformers',
                        types.SimpleNamespace(AutoTokenizer=DummyAutoTokenizer))
    rows = study.profile_lengths({'cpp': full}, ['cpp'],
                                 [{'name': 'testbert', 'pretrained': 'mock'}],
                                 {'train': 2, 'valid': 1, 'test': 1},
                                 tmp_path / 'outputs')
    assert rows[0]['samples'] == 4
    assert (tmp_path / 'outputs' / 'token_length_summary.csv').is_file()
    assert (tmp_path / 'outputs' / 'token_lengths_cpp_testbert.csv').is_file()
    assert (tmp_path / 'outputs' / 'token_length_cdf_cpp_testbert.png').is_file()
    assert rows[0]['max_tokens'] > 0
    assert rows[0]['over_128_count'] == 0


def test_completed_run_matches_epochs_and_length(tmp_path):
    root = tmp_path / 'out' / 'study_cpp_n6000_L256__bert_raw' / 'run'
    root.mkdir(parents=True)
    (root / 'run_info.json').write_text(json.dumps({
        'status': 'completed', 'dataset_id': 'abc', 'model': 'bert',
        'training_config': {'seed': 42, 'epochs': 10,
                            'max_length': 256, 'batch_size': 8,
                            'pretrained': 'google-bert/bert-base-uncased'}}))
    (root / 'metrics.json').write_text('{}')
    exp = {'name': 'bert_raw', 'model': 'bert'}
    cfg = {'seed': 42, 'epochs': 10, 'max_length': 256, 'batch_size': 8,
           'pretrained': 'google-bert/bert-base-uncased'}
    assert study.completed_run(root.parents[1], root.parent.name, 'abc', exp, cfg) == root
    assert study.completed_run(root.parents[1], root.parent.name, 'wrong', exp, cfg) is None
    assert study.completed_run(root.parents[1], root.parent.name, 'abc', exp, {**cfg, 'epochs': 25}) is None
    assert study.completed_run(root.parents[1], root.parent.name, 'abc', exp, {**cfg, 'max_length': 512}) is None


def test_only_best_checkpoint_survives(tmp_path):
    run = tmp_path / 'run'
    (run / 'best').mkdir(parents=True)
    (run / 'checkpoints').mkdir()
    (run / 'best' / 'best_epoch.txt').write_text('3')
    for i in range(1, 5):
        (run / 'checkpoints' / f'epoch_{i:03d}.pt').write_text('dummy')
    study.cleanup_checkpoints(run)
    assert [p.name for p in (run / 'checkpoints').iterdir()] == ['epoch_003.pt']


def test_end_to_end_mean_100_contest_study(tmp_path, monkeypatch):
    """Full selection -> training -> outputs with a tiny synthetic manifest."""
    import hashlib
    import yaml
    root = tmp_path / 'proj'
    artifacts = root / 'artifacts'
    (artifacts / 'splits').mkdir(parents=True)
    (root / 'configs').mkdir(parents=True)
    data = root / 'data'
    user_split = {'train': [], 'valid': [], 'test': []}
    selected = {}
    for sp, number in (('train', 8), ('valid', 4), ('test', 4)):
        for i in range(number):
            user = f'{sp}_{i}'
            user_split[sp].append(user)
            contest = 'abc050'
            code = data / contest / user / f'{i + 1}.txt'
            code.parent.mkdir(parents=True, exist_ok=True)
            code.write_text('int main(){return 0;}\n' * (i + 1), encoding='utf-8')
            selected[user] = [100.0 + i, [[str(i+1), 0, 0]]]
    manifest_path = artifacts / 'manifest_100.jsonl'
    with manifest_path.open('w', encoding='utf-8') as file:
        file.write(json.dumps({'_meta': {'version': 1}}) + '\n')
        for i in range(50, 150):
            c = f'abc{i:03d}'
            row = {'c': c, 'u': selected if i == 50 else {},
                   'p': ['abc050_a'], 'l': ['C++17 (GCC 9.2.1)']}
            file.write(json.dumps(row) + '\n')
    split_path = artifacts / 'splits' / 'manifest_100_seed42.json'
    split_path.write_text(json.dumps({
        **user_split, 'seed': 42, 'manifest_sha256': study.digest(manifest_path),
        'manifest_path': str(manifest_path), 'manifest_file': manifest_path.name
    }), encoding='utf-8')
    config = {
        'data_dir': str(data), 'artifacts_dir': 'artifacts', 'outputs_dir': 'outputs',
        'contest_first': 50, 'contest_last': 149, 'selection_seed': 42,
        'languages': ['cpp'], 'train_sizes': [2, 4],
        'caps': {'valid': 2, 'test': 2}, 'candidate_factor': 2,
        'profile_caps': {'train': 0, 'valid': 0, 'test': 0},
        'training': {'mean': {}, 'bert': {'epochs': 10},
                     'codebert': {'epochs': 10}, 'ast_mlp': {'epochs': 10}},
        'models': [{'name': 'mean', 'model': 'mean', 'features': 'none', 'preprocessing': []}],
    }
    config_path = root / 'configs' / 'language_size_study.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    # In this synthetic test we don't use AST features; pretend grammar is available.
    import src.halfday as halfday
    monkeypatch.setattr(halfday, 'parser_for', lambda language: object())
    results = study.main(['--config', str(config_path), '--skip-profile'])
    assert len(results) == 2
    all_info = [json.loads((r / 'run_info.json').read_text()) for r in results]
    assert sorted(x['samples']['train'] for x in all_info) == [2, 4]
    assert all(x['samples']['valid'] == 2 and x['samples']['test'] == 2 for x in all_info)
    assert all(x['contest_count'] == 100 and x['status'] == 'completed' for x in all_info)
    assert all((r / 'metrics.json').exists() for r in results)
    assert len(study.main(['--config', str(config_path), '--skip-profile'])) == 2
