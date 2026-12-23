"""Offline validation of clustering-size experiment; no transformers downloads."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cluster_sizes as sz


def setup_study(tmp_path, *, sizes=(18, 24, 30), bad_test=False):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "clustering.yaml").write_text(
        "data_dir: raw\nseed: 42\nclusters: [2]\nsvd_components: 3\nmax_features: 100\n",
        encoding="utf-8")
    rows = []
    all_ids = {}
    for i in range(max(sizes) + 12):
        if i < max(sizes):
            user = f"train{i:04d}"
            split = "train"
        elif i < max(sizes) + 6:
            user = f"val{i:04d}"
            split = "valid"
        else:
            user = f"test{i:04d}"
            split = "test"
        sid = str(1000 + i)
        code_file = tmp_path / "raw" / "abc100" / user / f"{sid}.txt"
        code_file.parent.mkdir(parents=True, exist_ok=True)
        code_file.write_text(f"int x = {i}; for(int j = 0; j < x; j++) x += j;\n", encoding="utf-8")
        code_file.with_suffix('.json').write_text(json.dumps({'language': 'C++ (GCC 9.2.1)'}))
        rows.append((user, sid, float(400 + i * 20)))
        all_ids.setdefault(split, []).append(f"abc100/{user}/{sid}")
    manifest = tmp_path / "artifacts" / "manifest.jsonl"
    manifest.parent.mkdir()
    with manifest.open('w', encoding='utf-8') as fh:
        fh.write(json.dumps({'_meta': {'version': 1}}) + '\n')
        fh.write(json.dumps({'c': 'abc100', 'u': {user: [rating, [sid]] for user,sid,rating in rows}}) + '\n')
    for n in sizes:
        selection = {'train': all_ids['train'][:n], 'valid': all_ids['valid'],
                     'test': all_ids['test'][:]}
        if bad_test and n == sizes[1]:
            selection['test'][-1] = all_ids['train'][0]
        sel_file = tmp_path / 'artifacts' / f'samples_{n}.json'
        sel_file.write_text(json.dumps(selection))
        run_dir = tmp_path / 'outputs' / f'study_cpp_n{n}_L256__codebert_raw' / 'done'
        run_dir.mkdir(parents=True)
        (run_dir / 'run_info.json').write_text(json.dumps({
            'status': 'completed', 'sample_ids_file': str(sel_file),
            'manifest': str(manifest), 'dataset_id': f'data-{n}',
        }), encoding='utf-8')
    return tmp_path / 'configs' / 'clustering.yaml'


def test_read_study_and_validate_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(sz, 'SIZES', (18, 24, 30))
    cfg = setup_study(tmp_path)
    refs = {n: sz.load_reference(tmp_path, n, 256) for n in sz.SIZES}
    assert sz.check_paired(refs, require_val_test=6) is True
    assert refs[24]['dataset_id'] == 'data-24'
    assert sz.run(config=cfg, dry_run=True, require_val_test=6) is None
    assert not (tmp_path / 'outputs' / 'clustering_sizes').exists()


def test_bad_held_out_selection_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(sz, 'SIZES', (18, 24, 30))
    cfg = setup_study(tmp_path)
    refs = {n: sz.load_reference(tmp_path, n, 256) for n in sz.SIZES}
    refs[24]["ids"]["test"][-1] = "abc101/other_user/9999"
    with pytest.raises(ValueError, match='sample IDs differ'):
        sz.check_paired(refs, require_val_test=6)


def test_tfidf_full_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(sz, 'SIZES', (18, 24, 30))
    cfg = setup_study(tmp_path)
    out = sz.run(config=cfg, models=('tfidf',), output_dir=tmp_path / 'results',
                 clusters=[2], require_val_test=6)
    assert (out / 'run_info.json').is_file()
    compare = pd.read_csv(out / 'comparison.csv')
    assert len(compare) == 3
    assert compare['train_size'].tolist() == [18, 24, 30]
    assert set(compare['dataset_id']) == {'data-18', 'data-24', 'data-30'}
    assert (out / 'test_ari_rating_color_k2.png').is_file()
    for n in sz.SIZES:
        m = out / f'n{n}' / 'tfidf'
        assert (m / 'assignments.csv').exists()
        assert (m / 'confusion_matrix_k2.png').exists()
        assert (m / 'metrics.csv').exists()
    assert sz.run(config=cfg, models=('tfidf',), output_dir=out,
                  clusters=[2], require_val_test=6) == out
    assert len(pd.read_csv(out / 'comparison.csv')) == 3


def test_transformer_union_reused_three_sizes(tmp_path, monkeypatch):
    monkeypatch.setattr(sz, 'SIZES', (18, 24, 30))
    cfg = setup_study(tmp_path)
    calls = []

    def fake_embedding(groups, name, config, seed, output):
        calls.append((name, {k: len(v) for k, v in groups.items()}))
        features = {}
        for split, rows in groups.items():
            values = []
            for idx, r in enumerate(rows):
                # Deterministic synthetic code-like embeddings, not from Rating.
                v = int(r['sample_id'].rsplit('/', 1)[-1])
                values.append([np.sin(v), np.cos(v), (v % 7) / 7, 1.0])
            features[split] = np.asarray(values, dtype=np.float32)
        return features, {}

    monkeypatch.setattr(sz.cluster, 'transformer_embeddings', fake_embedding)
    out = sz.run(config=cfg, models=('bert',), output_dir=tmp_path / 'fake-bert',
                 clusters=[2], require_val_test=6)
    assert len(calls) == 1
    assert calls[0][1] == {'train': 30, 'valid': 6, 'test': 6}
    for n in sz.SIZES:
        assert (out / f'n{n}' / 'bert' / 'assignments.csv').is_file()
    assert len(pd.read_csv(out / 'comparison.csv')) == 3


def test_strict_size_and_user_disjoint(tmp_path, monkeypatch):
    monkeypatch.setattr(sz, 'SIZES', (18, 24, 30))
    cfg = setup_study(tmp_path)
    refs = {n: sz.load_reference(tmp_path, n, 256) for n in sz.SIZES}
    refs[18]['ids']['train'].pop()
    with pytest.raises(ValueError, match='Expected 18'):
        sz._validate_selection(refs[18]['ids'], 18)
    ids = refs[24]['ids']
    ids['test'].append(ids['train'][2])
    with pytest.raises(ValueError, match='Sample ID leakage'):
        sz._validate_selection(ids, 24)


def test_new_reference_ignores_base_and_wrong_token_length(tmp_path):
    from src.common.run_layout import make_run_dir, write_metadata
    setup_study(tmp_path)
    info_path = tmp_path / "outputs/study_cpp_n18_L256__codebert_raw/done/run_info.json"
    ref = json.loads(info_path.read_text())
    for suffix, length in [("L256", 256), ("L512", 512), ("base", None)]:
        run, info = make_run_dir(tmp_path / "outputs", dataset_id="1" * 64,
                                 label=f"study_cpp_n18_{suffix}", experiment={"model": "codebert"}, cfg={})
        info.update(status="completed", experiment=f"study_cpp_n18_{suffix}__codebert_raw",
                    training_config={"max_length": length} if length else {},
                    manifest=ref["manifest"], sample_ids_file=ref["sample_ids_file"])
        write_metadata(run, info)
        if length == 256:
            expected = run
    info_path.unlink()
    assert sz.load_reference(tmp_path, 18, 256)["run_dir"] == str(expected)
