"""Network-free regression tests for the binary rating classification pipeline."""
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src.binary_rating import (binary_labels, check_cpp, report_scores, draw_confusion,
                               save_prediction_results, draw_roc_pr, run)
from src.models.binary_rating.ast_sequence import to_ast_text


def test_gray_boundary():
    rows = [{'rating': x} for x in (0, 1, 399, 400, 401, 2799, 2800)]
    assert binary_labels(rows).tolist() == [1, 1, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        binary_labels([{'rating': -1}])
    with pytest.raises(ValueError):
        binary_labels([{'rating': float('nan')}])


def test_f1_auc_and_confusion(tmp_path):
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([.95, .1, .05, .75, .20, .9])
    result = report_scores(y, p)
    assert result['gray_f1'] == pytest.approx(2 / 3)
    assert result['gray_recall'] == pytest.approx(2 / 3)
    assert result['macro_f1'] == pytest.approx(2 / 3)
    draw_confusion(tmp_path, y, p, "Test")
    draw_roc_pr(tmp_path, y, p, "Test")
    matrix = pd.read_csv(tmp_path / 'confusion_matrix.csv').iloc[:, 1:].to_numpy()
    assert matrix.tolist() == [[2, 1], [1, 2]]
    assert (tmp_path / 'confusion_matrix.png').stat().st_size > 3000
    assert (tmp_path / 'roc_pr_curves.png').stat().st_size > 3000


def test_single_label_auc_not_invented():
    result = report_scores([0, 0, 0], [.1, .1, .1])
    assert result['roc_auc'] is None
    assert result['pr_auc_gray'] is None


def test_cpp_only_rejects_non_cpp():
    groups = {'train': [{'sample_id': 'a', 'language': 'C++ (GCC 9.2)'}],
              'valid': [{'sample_id': 'b', 'language': 'GNU C++17'}],
              'test': [{'sample_id': 'c', 'language': 'Python (3.11)'}]}
    with pytest.raises(ValueError, match='non-C\\+\\+'):
        check_cpp(groups)
    groups['test'][0]['language'] = 'C++20'
    check_cpp(groups)


def test_real_ast_nodes_not_raw_text():
    class Node:
        def __init__(self, type_, children=(), named=True, err=False):
            self.type, self.named_children, self.is_named, self.has_error = type_, children, named, err
    class Parser:
        def parse(self, value):
            assert value == b'int main(){}'
            return types.SimpleNamespace(root_node=Node('translation_unit', (
                Node('function_definition', (Node('primitive_type'), Node('compound_statement'))),)))
    text, meta = to_ast_text('int main(){}', Parser())
    assert text == 'translation_unit function_definition primitive_type compound_statement'
    assert 'main' not in text
    assert not meta['has_error'] and not meta['node_limit_hit']
    short, meta = to_ast_text('int main(){}', Parser(), max_nodes=2)
    assert len(short.split()) == 2 and meta['node_limit_hit']


@pytest.mark.parametrize("custom", [False, True])
def test_runner_same_ids_and_Cpp_only(tmp_path, monkeypatch, custom):
    from src.common.studies import study_path
    import src.binary_rating as binary
    config_dir = tmp_path / 'configs'
    config_dir.mkdir()
    code = tmp_path / 'cpp_files'
    code.mkdir()
    config = config_dir / 'binary_rating.yaml'
    config.write_text(yaml.safe_dump({'data_dir': 'cpp_files', 'max_length': 256,
                                      'expected_heldout': 2, 'transformer': {'epochs': 1}}))
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('{"_meta":{"version":1}}\n')
    individuals = {}
    ids = {'train': [], 'valid': [], 'test': []}
    for split, count in [('train', 5), ('valid', 2), ('test', 2)]:
        for idx in range(count):
            sid = f'abc100/{split}{idx}/1234'
            src = code / f'{split}{idx}.txt'
            src.write_text('int main() {return 0;}', encoding='utf-8')
            ids[split].append(sid)
            individuals[sid] = {'sample_id': sid, 'user_id': f'{split}{idx}',
                                'contest_id': 'abc100', 'language': 'C++ (GCC 9.2)',
                                'path': src, 'rating': 200 if idx % 2 == 0 else 800}
    refs = {}
    for n in binary.SIZES:
        selection = {'train': ids['train'][:2] if n == 6000 else ids['train'][:4] if n == 12000 else ids['train'],
                     'valid': ids['valid'], 'test': ids['test']}
        refs[n] = {'ids': selection, 'manifest': manifest, 'run_dir': 'dummy', 'dataset_id': str(n)}
    monkeypatch.setattr(binary, 'load_reference', lambda project, n, maxlen, explicit: refs[n])
    monkeypatch.setattr(binary, 'check_paired', lambda refs, require_val_test: True)
    monkeypatch.setattr(binary, 'fetch_records', lambda manifest, selected, root: {
        split: [individuals[s] for s in selected[split]] for split in binary.SPLITS})
    monkeypatch.setattr(binary, 'code_dir', lambda project, cfg, data_dir: code)
    assert run(config=config, check_only=True) is None
    assert not (tmp_path / 'outputs').exists()
    from src.models.binary_rating import transformer
    def stub(*args):
        name, groups, texts, destination, cfg, seed, draw_training = args
        assert set(texts) == set(individuals)
        assert all('main' in text for text in texts.values())
        return np.array([.9, .1])
    monkeypatch.setattr(transformer, 'train_binary_transformer', stub)
    destination = run(config=config, models=('bert_raw',), output_dir=tmp_path / 'results' if custom else None)
    comparison = pd.read_csv(destination / 'comparison.csv')
    assert len(comparison) == 6  # 3 study train sizes × (majority + bert_raw)
    assert set(comparison.model) == {'majority', 'bert_raw'}
    for n in binary.SIZES:
        pred = pd.read_csv(study_path(destination, f"n{n}/bert_raw") / "predictions.csv")
        assert pred.sample_id.tolist() == ids['test']
        assert (study_path(destination, f"n{n}/majority") / "confusion_matrix.png").exists()
    # All models complete; the same folder can be reused without refitting.
    assert run(config=config, models=('bert_raw',), output_dir=destination) == destination


@pytest.mark.parametrize("loss", ["cross_entropy", "focal"])
def test_binary_transformer_mock_model_two_logits(tmp_path, monkeypatch, loss):
    import torch
    from torch import nn
    from src.models.binary_rating.transformer import train_binary_transformer
    from src.binary_rating import draw_training

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            tokens = [[ord(c) % 20 + 1 for c in t[:8]] for t in texts]
            return {'input_ids': tokens, 'attention_mask': [[1] * len(t) for t in tokens]}
        def pad(self, batch, **kwargs):
            maxlen = max(len(p['input_ids']) for p in batch)
            return {key: torch.tensor([row[key] + [0] * (maxlen - len(row[key])) for row in batch])
                    for key in ('input_ids', 'attention_mask')}
    class FakeTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs): return Tokenizer()
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=8)
            self.embed = nn.Embedding(30, 8)
        def forward(self, input_ids=None, attention_mask=None):
            return types.SimpleNamespace(last_hidden_state=self.embed(input_ids))
    class FakeModel:
        @staticmethod
        def from_pretrained(*args, **kwargs): return Encoder()
    fake = types.ModuleType('transformers')
    fake.AutoModel = FakeModel
    fake.AutoTokenizer = FakeTokenizer
    fake.get_linear_schedule_with_warmup = lambda opt, **kwargs: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    monkeypatch.setitem(sys.modules, 'transformers', fake)
    groups, texts = {}, {}
    for split, count in [('train', 8), ('valid', 4), ('test', 4)]:
        group = []
        for i in range(count):
            sid = f'{split}/{i}'
            group.append({'sample_id': sid, 'rating': 399 if i % 2 == 0 else 400})
            texts[sid] = f'int x{i} = {i};'
        groups[split] = group
    out = tmp_path / 'model'
    out.mkdir()
    p = train_binary_transformer('codebert_raw', groups, texts, out,
                                 {'epochs': 2, 'batch_size': 4, 'max_length': 16, 'loss': loss,
                                  'class_weights': 'balanced'}, 42, draw_training)
    assert p.shape == (4,)
    assert np.all((p >= 0) & (p <= 1))
    info = json.loads((out / 'model_info.json').read_text())
    assert info["loss"] == loss
    if loss == "focal":
        assert info["loss_config"]["gamma"] == 2.0
    assert info['trained_epochs'] == 2 and info['early_stopping'] is False
    assert len(pd.read_csv(out / 'history.csv')) == 2
    assert (out / 'best.pt').exists()
    assert (out / 'last.pt').exists()  # saved even with save_all_checkpoints=false
    assert info['last_checkpoint'] == 'last.pt'
    assert info['best_checkpoint'] == 'best.pt'
    assert info['last_epoch_in_stage'] == 2
    assert info['last_checkpoint_is_weights_only'] is False
    last = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
    best = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    assert all(k in last for k in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'rng_state', 'epoch'))
    assert last['epoch'] == 2 and best['epoch'] in (1, 2)
    assert last['model_state_dict'].keys() == best['model_state_dict'].keys()
    assert (out / 'learning_curves.png').exists()
    assert not (out / 'checkpoints').exists()
