"""C++ RAW-code Rating regression: Ridge and Random Forest at 6k/12k/20k.

Uses immutable selections from the existing study_cpp_n*_L256 experiments.
TF-IDF, SVD, and StandardScaler are fitted on TRAIN independently per size;
all three datasets MUST use identical validation/test sample IDs and labels.

This module reuses unchanged model+feature helpers from the earlier 20k
regression script but does not mutate its global TRAIN_SIZE or config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
from src.common.studies import study_dir, study_path, study_run

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src import raw_cpp20000_regression as base

SIZES = (6000, 12000, 20000)
SPLITS = ('train', 'valid', 'test')
METHODS = ('ridge', 'random_forest')


def _sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_ids(ids):
    # Order-aware hash: data representations & output order are reproducible.
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def validate_and_load(config, *, explicit_runs=None, data_dir=None):
    """Load all sizes, verify invariants, and return ordered records + lineage."""
    from src.cluster import code_dir, fetch_records
    from src.cluster_sizes import load_reference

    config_file = Path(config).expanduser().resolve()
    project = config_file.parent.parent
    cfg = yaml.safe_load(config_file.read_text(encoding='utf-8-sig')) or {}
    if int(cfg.get('max_length', 256)) != 256:
        raise ValueError('Only existing C++ L256 study selections are used; max_length must be 256')
    expected_heldout = int(cfg.get('heldout_samples', 800))
    if expected_heldout < 1:
        raise ValueError('heldout_samples must be positive')
    if set(cfg.get('features', {})) == set():
        raise ValueError('features section is required')
    for name in METHODS:
        if name not in cfg:
            raise ValueError(f'Missing {name} model settings')
    references = {}
    raw_root = code_dir(project, cfg, data_dir)
    for n in SIZES:
        ref = load_reference(project, n, 256, (explicit_runs or {}).get(n))
        ids = ref['ids']
        for s in SPLITS:
            desired = n if s == 'train' else expected_heldout
            if len(ids[s]) != desired or len(set(ids[s])) != desired:
                raise ValueError(f'n={n} {s}: expected {desired} distinct sample IDs, got {len(ids[s])}')
        if any(set(ids[a]) & set(ids[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]):
            raise ValueError(f'n={n}: sample IDs overlap across splits')
        owners = {}
        for s in SPLITS:
            for sid in ids[s]:
                parts = sid.split('/')
                if len(parts) != 3 or not all(parts):
                    raise ValueError(f'n={n}: invalid sample_id {sid!r}')
                owner = parts[1]
                previous = owners.setdefault(owner, s)
                if previous != s:
                    raise ValueError(f'n={n}: user {owner!r} present in {previous} and {s}')
        references[n] = ref

    # Compare held-out IDs BEFORE reading large code files. Order may differ,
    # but the identity of held-out examples must not change across sizes.
    first = references[SIZES[0]]['ids']
    for n in SIZES[1:]:
        for s in ('valid','test'):
            if set(references[n]['ids'][s]) != set(first[s]):
                raise ValueError(f'n={n}: {s} sample IDs differ from n={SIZES[0]}; '
                                 'a paired sample-size comparison would be invalid')

    records_by_size = {}
    for n in SIZES:
        ref = references[n]
        groups = fetch_records(ref['manifest'], ref['ids'], raw_root)
        for s in SPLITS:
            indexed = {r['sample_id']: r for r in groups[s]}
            if len(indexed) != len(groups[s]) or set(indexed) != set(ref['ids'][s]):
                raise ValueError(f'n={n}/{s}: missing or duplicate manifest records')
            groups[s] = [indexed[sid] for sid in ref['ids'][s]]
            for row in groups[s]:
                if 'c++' not in str(row['language']).lower():
                    raise ValueError(f'n={n}/{s}: non-C++ submission {row["sample_id"]}: {row["language"]}')
                rating = float(row['rating'])
                if not np.isfinite(rating) or rating < 0:
                    raise ValueError(f'n={n}/{s}: invalid Rating {row["sample_id"]}: {rating}')
                if not Path(row['path']).is_file():
                    raise FileNotFoundError(f'missing source code: {row["path"]}')
        records_by_size[n] = groups

    expected_rating = {
        s: {r['sample_id']: float(r['rating']) for r in records_by_size[SIZES[0]][s]}
        for s in ('valid','test')
    }
    for n in SIZES[1:]:
        for s in ('valid', 'test'):
            for row in records_by_size[n][s]:
                if float(row['rating']) != expected_rating[s][row['sample_id']]:
                    raise ValueError(f'n={n}/{s}: rating label changed: {row["sample_id"]}')

    nested = all(set(references[a]['ids']['train']).issubset(
        references[b]['ids']['train']) for a,b in zip(SIZES, SIZES[1:]))
    if not nested:
        print('WARNING: Train samples are not nested across sizes; differences may reflect sample composition.')

    lineage = {
        'experiment': 'C++ raw-source Rating regression; Ridge / RandomForest; 3 sample sizes',
        'sizes': list(SIZES),
        'heldout_samples': expected_heldout,
        'heldout_ids_sha256': {s: _sha256_ids(sorted(first[s])) for s in ('valid','test')},
        'nested_train': nested,
        'config': cfg,
        'raw_code_root': str(raw_root),
        'references': {str(n): {
            'run_dir': str(references[n]['run_dir']),
            'dataset_id': references[n].get('dataset_id'),
            'manifest': str(references[n]['manifest']),
            'manifest_sha256': _sha256_file(references[n]['manifest']),
            'ids_sha256': {s: _sha256_ids(references[n]['ids'][s]) for s in SPLITS},
            'counts': {s:len(references[n]['ids'][s]) for s in SPLITS},
        } for n in SIZES},
    }
    return records_by_size, lineage, cfg, project


def plot_comparison(result_frame, out):
    for metric, y_label in [('test_mae', 'Test MAE (Rating points; lower is better)'),
                            ('test_rmse', 'Test RMSE (Rating points; lower is better)'),
                            ('test_spearman', 'Test Spearman correlation (higher is better)')]:
        fig, ax = plt.subplots(figsize=(8.2, 5.0), layout='constrained')
        for name in METHODS:
            subset = result_frame.loc[result_frame['model'] == name].sort_values('train_size')
            if len(subset):
                ax.plot(subset['train_size'], subset[metric], marker='o', label=name)
        ax.set_xticks(SIZES)
        ax.set(xlabel='Training C++ submissions', ylabel=y_label,
               title=f'Raw C++: Ridge vs Random Forest ({metric})')
        ax.grid(alpha=0.25)
        ax.legend(loc='best')
        fig.savefig(out / f'comparison_{metric}.png', dpi=150)
        plt.close(fig)


def run(config='configs/raw_cpp_sizes_regression.yaml', *, methods=METHODS,
        run_dirs=None, data_dir=None, output_dir=None, check_only=False):
    requested = METHODS if 'all' in methods else tuple(dict.fromkeys(methods))
    if not requested or any(m not in METHODS for m in requested):
        raise ValueError(f'Choose only {METHODS}, or all')
    groups_by_size, lineage, cfg, project = validate_and_load(
        config, explicit_runs=run_dirs, data_dir=data_dir)
    for n in SIZES:
        ys = base._labels(groups_by_size[n])
        print(f'n={n}: Train={len(ys["train"])} Validation={len(ys["valid"])} '
              f'Test={len(ys["test"])} | Train median Rating={np.median(ys["train"]):.2f}', flush=True)
    print(f'Validation/Test IDs and labels identical; nested Train: {lineage["nested_train"]}', flush=True)
    if check_only:
        print('CHECK ONLY: no feature fitting, model training or output creation.', flush=True)
        return None

    out = study_dir(project, "raw_cpp_sizes_regression", output_dir)
    run_info = out / 'run_info.json'
    if output_dir and out.exists() and any(out.iterdir()):
        if not run_info.is_file() or json.loads(run_info.read_text(encoding='utf-8')) != lineage:
            raise ValueError('Existing --output-dir uses different study data or settings; choose new folder')
    out.mkdir(parents=True, exist_ok=True)
    run_info.write_text(json.dumps(lineage, ensure_ascii=False, indent=2), encoding='utf-8')
    scorefile = out / 'comparison.csv'
    completed = pd.read_csv(scorefile, encoding='utf-8-sig').to_dict('records') if scorefile.is_file() else []

    for n in SIZES:
        groups = groups_by_size[n]
        labels = base._labels(groups)
        middle = float(np.median(labels['train']))
        average = float(np.mean(labels['train']))
        if float(np.std(labels['train'])) <= 0:
            raise ValueError(f'n={n}: Train Rating has zero variance')
        dirname = out / f'n{n}'
        dirname.mkdir(parents=True, exist_ok=True)

        # Record a train-derived no-learning baseline for contextual comparison.
        for label, value in [('mean_baseline', average), ('median_baseline', middle)]:
            v = base.metrics(labels['valid'], np.full(len(labels['valid']), value), middle)
            t = base.metrics(labels['test'], np.full(len(labels['test']), value), middle)
            base_row = {
                'model': label, 'train_size': n,
                'dataset_id': lineage['references'][str(n)]['dataset_id'],
                'valid_mae': v['mae'], 'valid_rmse': v['rmse'],
                'valid_spearman': v['spearman'], 'valid_rmae': v['rmae'],
                'test_mae': t['mae'], 'test_rmse': t['rmse'],
                'test_spearman': t['spearman'], 'test_rmae': t['rmae'],
                'best_epoch': None, 'elapsed_seconds': 0.0,
            }
            completed = [r for r in completed if not (r['model'] == label and int(r['train_size']) == n)]
            completed.append(base_row)

        # Feature extraction is independent for each Train size; cache in size folder.
        paths = {m: study_path(out, f"n{n}/{m}") for m in requested}
        todo = [m for m, path in paths.items() if not ((path / "metrics.json").is_file() and
                                                       (path / "predictions.csv").is_file())]
        if todo:
            feature_dir = dirname / '_features'
            pipeline_path = feature_dir / 'feature_pipeline.joblib'
            cached = {s: feature_dir / f'{s}.npy' for s in SPLITS}
            if all(p.is_file() for p in [pipeline_path, *cached.values()]):
                print(f'n={n}: REUSE Train-only TF-IDF+SVD+scaler', flush=True)
                xs = {s: np.load(cached[s], allow_pickle=False) for s in SPLITS}
                if any(len(xs[s]) != len(labels[s]) for s in SPLITS):
                    raise ValueError(f'n={n}: cached feature lengths mismatch; choose fresh output folder')
            else:
                if feature_dir.exists() and any(feature_dir.iterdir()):
                    raise FileExistsError(f'Incomplete feature cache: {feature_dir}')
                feature_dir.mkdir(exist_ok=True)
                print(f'n={n}: FIT Train-only TF-IDF+SVD+scaler', flush=True)
                xs, pipeline = base.prepare_features(groups, cfg)
                for s in SPLITS:
                    np.save(cached[s], xs[s], allow_pickle=False)
                joblib.dump(pipeline, pipeline_path)
            fit_cfg = {**cfg, '_dataset_id': lineage['references'][str(n)]['dataset_id']}
            for method in todo:
                path = paths[method]
                if path.exists():
                    raise FileExistsError(f'Partial model output: {path}. Use fresh output dir or inspect failure.')
                print(f'n={n}: TRAIN {method}', flush=True)
                start = time.monotonic()
                with study_run(out, f"n{n}/{method}", groups=groups, dataset_id=fit_cfg["_dataset_id"],
                               label=f"study_cpp_n{n}", task="regression", representation="tfidf_svd",
                               model=method, seed=cfg.get("seed", 42), cfg=cfg.get(method, {}),
                               extra={"features": cfg.get("features", {})}) as path:
                    _, predictions, result = base.fit_one(method, xs, labels, fit_cfg, path)
                    base._write_prediction_files(path, groups['test'], labels['test'], predictions, result)
                    result['elapsed_wall_seconds'] = round(time.monotonic() - start, 2)
                    # Keep original metrics.json synced with the additional metadata.
                    (path / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                               allow_nan=False), encoding='utf-8')
                print(f'n={n}: DONE {method} -> Test MAE={result["test_mae"]:.2f}', flush=True)
        for method in requested:
            path = study_path(out, f"n{n}/{method}") / "metrics.json"
            if path.is_file():
                item = json.loads(path.read_text(encoding='utf-8'))
                completed = [r for r in completed if not (r['model'] == method and
                                                         int(r['train_size']) == n)]
                completed.append({k:v for k,v in item.items() if k != 'metrics'})
        frame = pd.DataFrame(completed).sort_values(['model','train_size'])
        frame.to_csv(scorefile, index=False, encoding='utf-8-sig')
        plot_comparison(frame, out)
    print(f'RESULTS: {out}', flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Raw C++ Rating regression: Ridge/RF at 6000/12000/20000')
    ap.add_argument('--config', default='configs/raw_cpp_sizes_regression.yaml')
    ap.add_argument('--methods', nargs='+', default=['all'], choices=[*METHODS,'all'])
    ap.add_argument('--data-dir', help='Original AtCoder dataset folder')
    ap.add_argument('--output-dir', help='Fixed output folder (reuse previous results)')
    ap.add_argument('--check-only', action='store_true')
    for n in SIZES:
        ap.add_argument(f'--run-dir-{n}', help=f'Existing study_cpp_n{n}_L256 run folder')
    opts = ap.parse_args(argv)
    if 'all' in opts.methods and len(opts.methods) > 1:
        ap.error('Use --methods all or individual methods')
    chosen = METHODS if opts.methods == ['all'] else tuple(opts.methods)
    run(config=opts.config, methods=chosen, data_dir=opts.data_dir,
        output_dir=opts.output_dir, check_only=opts.check_only,
        run_dirs={n: getattr(opts, f'run_dir_{n}') for n in SIZES})


if __name__ == '__main__':
    main()
