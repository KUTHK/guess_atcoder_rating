"""Regression checks for the 4-view <=512 C++ experiment (no model downloads)."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import short512_study as s


class ToySample:
    def __init__(self, tmp_path, submission, raw='x', ast='AST', lang='C++17 (GCC 9.2.1)', split='train'):
        self.contest = 'abc050'
        self.user = f'{split}_{submission}'
        self.submission = str(submission)
        self.rating = 600.0
        self.problem = 'abc050_a'
        self.language = lang
        self.raw = raw
        self.ast = ast
        self.path = Path(tmp_path) / 'abc050' / self.user / f'{submission}.txt'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(raw, encoding='utf-8')
        self.sample_id = f'abc050:{submission}'

    def detected_language(self):
        return self.language


class DummyTokenizer:
    def __init__(self, mod):
        self.mod = mod

    def __call__(self, text, **kw):
        assert kw['truncation'] is True
        assert kw['max_length'] == 513
        assert kw['add_special_tokens'] is True
        # The passed integer is the full length, including special tokens.
        length = int(text.split(':')[-1]) + self.mod
        return {'input_ids': list(range(min(length, kw['max_length'])))}


def checker():
    c = s.FourWayLengthChecker.__new__(s.FourWayLengthChecker)
    c.limit = 512
    c.models = {'bert': DummyTokenizer(0), 'codebert': DummyTokenizer(1)}
    c.experiments = s.make_experiments()
    c.represent = lambda x, exp: (x.ast if exp['features'] == 'ast_tokens' else x.raw)
    return c


def test_four_views_must_all_fit_including_special_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'language_id', lambda lang: 'cpp' if lang.startswith('C++') else 'python')
    c = checker()
    fits = ToySample(tmp_path, 'a', raw='raw:511', ast='ast:511')
    reason, lengths = c.check(fits)
    assert reason == 'ok'
    assert lengths == {'bert_raw': 511, 'codebert_raw': 512,
                       'bert_ast': 511, 'codebert_ast': 512}
    codebert_too_long = ToySample(tmp_path, 'b', raw='raw:512', ast='ast:511')
    reason, _ = c.check(codebert_too_long)
    assert reason == 'over512_codebert_raw'
    ast_too_long = ToySample(tmp_path, 'c', raw='raw:511', ast='ast:512')
    reason, _ = c.check(ast_too_long)
    assert reason == 'over512_codebert_ast'
    python = ToySample(tmp_path, 'd', raw='raw:1', ast='ast:1', lang='Python 3')
    assert c.check(python)[0] == 'not_cpp'


def test_filtered_samples_are_shared_for_all_models_and_resumable(tmp_path):
    data = {
        'train': [ToySample(tmp_path, f't{i}', split='train') for i in range(6)],
        'valid': [ToySample(tmp_path, f'v{i}', split='valid') for i in range(3)],
        'test': [ToySample(tmp_path, f'e{i}', split='test') for i in range(3)],
    }
    caps = {'train': 3, 'valid': 2, 'test': 2}
    class Check:
        times = 0
        def check(self, sample):
            self.times += 1
            return ('ok', {'bert_raw': 25, 'codebert_ast': 30}) if not sample.submission.endswith('0') else ('over512_bert_raw', {})
    counter = Check()
    db = s.DecisionCache(tmp_path / 'lengths.sqlite')
    groups, counts = s.selected_dataset(data, db, counter, caps)
    db.close()
    assert {k:len(v) for k,v in groups.items()} == caps
    assert counts['train']['over512_bert_raw'] == 1
    calls = counter.times
    # Same selections can be rebuilt without checking the code/tokenizer again.
    db = s.DecisionCache(tmp_path / 'lengths.sqlite')
    groups2, _ = s.selected_dataset(data, db, counter, caps)
    db.close()
    assert calls == counter.times
    assert {k:[x.sample_id for x in v] for k,v in groups.items()} == {
        k:[x.sample_id for x in v] for k,v in groups2.items()}


def test_cache_names_distinguish_contest_split_models_and_seeds():
    cfg = {'training': {'bert': {'pretrained': 'b'}, 'codebert': {'pretrained': 'c'}},
           'selection_seed': 42, 'candidate_factor': 12,
           'caps': {'valid': 800, 'test': 800}, 'train_sizes': [6000, 12000, 20000]}
    assert s.policy_digest(cfg, 'manifest1', 'split1') != s.policy_digest(cfg, 'manifest2', 'split1')
    assert s.policy_digest(cfg, 'manifest1', 'split1') != s.policy_digest(cfg, 'manifest1', 'split2')
    seeded = copy.deepcopy(cfg)
    seeded['selection_seed'] = 43
    assert s.policy_digest(cfg, 'manifest1', 'split1') != s.policy_digest(seeded, 'manifest1', 'split1')
    assert s.candidate_cache(Path('/tmp'), 'm', 's', cfg) != s.candidate_cache(Path('/tmp'), 'm', 's', seeded)


def test_core_run_reuses_exactly_same_samples_for_256_and_512(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    (project / 'configs').mkdir(parents=True)
    (project / 'artifacts').mkdir()
    cfg_path = project / 'configs' / 'short512_study.yaml'
    cfg_path.write_text('''data_dir: data
artifacts_dir: artifacts
outputs_dir: outputs
contest_first: 50
contest_last: 149
selection_seed: 42
token_limit: 512
candidate_factor: 12
train_sizes: [2]
caps: {valid: 1, test: 1}
training:
  bert: {pretrained: google-bert/bert-base-uncased, epochs: 10, batch_size: 4, max_length: 512}
  codebert: {pretrained: microsoft/codebert-base, epochs: 10, batch_size: 4, max_length: 512}
''', encoding='utf-8')
    data = tmp_path / 'raw_data'
    data.mkdir()
    full = {
        'train': [ToySample(data, f't{i}', split='train') for i in range(3)],
        'valid': [ToySample(data, 'v1', split='valid')],
        'test': [ToySample(data, 'e1', split='test')],
    }
    monkeypatch.setattr(s, 'resolve_data_dir', lambda *_args: data)
    monkeypatch.setattr(s, 'select_manifest_pair', lambda *_args: (
        project/'artifacts'/'manifest.jsonl', project/'artifacts'/'split.json', 'manifestsha', 'splitsha'))
    monkeypatch.setattr(s, 'load_split', lambda _: {'seed': 42, 'train': [], 'valid': [], 'test': []})
    monkeypatch.setattr(s, 'load_or_filter', lambda *_args: (full, {}))
    monkeypatch.setattr(s, 'verify_groups', lambda *_args: None)
    monkeypatch.setattr(s, 'dataset_identity', lambda *_args: 'SAME_DATASET_ID')
    monkeypatch.setattr(s, 'grouped_sizes', lambda *_args: [(2, {'train': full['train'][:2], 'valid':full['valid'], 'test':full['test']})])
    monkeypatch.setattr(s, 'write_selection', lambda path, _: path.write_text('{}'))
    monkeypatch.setattr(s, 'completed_run', lambda *_args: None)
    monkeypatch.setattr(s, 'cleanup_checkpoints', lambda *_args: None)
    monkeypatch.setattr(s, 'write_summary', lambda *_args: None)
    calls = []
    def record(**kw):
        calls.append(kw)
        return tmp_path / 'run'
    monkeypatch.setattr(s, 'run_one', record)
    config = SimpleNamespace(
        config=str(cfg_path), sizes=None, data_dir=None, manifest=None, split_file=None,
        lengths=[256,512], candidate_factor=None, models=None, prepare_only=False,
        force_retrain=False, keep_all_checkpoints=False)
    s.run_study(config)
    assert len(calls) == 8
    assert {v['dataset_id'] for v in calls} == {'SAME_DATASET_ID'}
    assert {v['exp']['features'] for v in calls} == {'code_tokens', 'ast_tokens'}
    assert {v['settings']['max_length'] for v in calls} == {256,512}
    assert all(v['groups']['test'][0].sample_id == full['test'][0].sample_id for v in calls)
    assert all(v['settings']['early_stopping'] is False for v in calls)
    assert all(v['settings']['epochs'] == 10 for v in calls)
