"""Paired AtCoder language/sample-size experiments using an EXISTING manifest.

Use: python -m src.language_size_study --config configs/language_size_study.yaml --dry-run
     python -m src.language_size_study --config configs/language_size_study.yaml --profile-only
     python -m src.language_size_study --config configs/language_size_study.yaml --languages cpp

Never changes the latest manifest/split pointers. All training runs are fixed-epoch.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics

import yaml

from src.common.data_location import resolve_data_dir
from src.common.dataset import Sample
from src.common.manifest import contests
from src.common.sample_filter import dataset_hash, sample_fingerprints
from src.common.splits import load as load_split
from src.halfday import (candidate_pools, run_one, select_dataset,
                         write_selection, write_summary)
from src.run import digest
from src.halfday import study_settings
from src.common.run_layout import comparison_dir, representation_name
from src.experiment_index import regression_runs

SPLITS = ('train', 'valid', 'test')


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}


def matching_manifest(manifest, first, last):
    expected = {f'abc{i:03d}' for i in range(first, last + 1)}
    return {r['c'] for r in contests(manifest)} == expected


def select_manifest_pair(artifacts, first, last, manifest_arg=None, split_arg=None):
    """Find a SHA-matched 100-contest manifest/split; never use latest blindly."""
    if split_arg and not manifest_arg:
        raise ValueError('When using --split-file, also specify --manifest.')
    candidates = [Path(manifest_arg).resolve()] if manifest_arg else sorted(
        artifacts.glob('manifest*.jsonl'), key=lambda p: p.stat().st_mtime, reverse=True)
    for mp in candidates:
        if not mp.is_file() or not matching_manifest(mp, first, last):
            continue
        mdigest = digest(mp)
        split_candidates = ([Path(split_arg).resolve()] if split_arg else
                            sorted((artifacts / 'splits').glob('*.json'), reverse=True))
        for sp in split_candidates:
            if sp.is_file() and load_split(sp).get('manifest_sha256') == mdigest:
                return mp.resolve(), sp.resolve(), mdigest, digest(sp)
    raise FileNotFoundError(
        f'No manifest/split pair for abc{first:03d}..abc{last:03d}. '
        'Specify --manifest and --split-file from your existing 100-contest run. '
        'No files or pointers have been changed.')


def selection_cache_key(manifest_sha, split_sha, lang, max_train, valid_cap,
                        test_cap, factor, seed):
    raw = json.dumps([manifest_sha, split_sha, lang, max_train, valid_cap,
                      test_cap, factor, seed], separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def serial_sample(sample):
    return [sample.contest, sample.user, sample.submission, sample.rating,
            sample.problem, sample.language or sample.detected_language()]


def unserial_sample(row, data_dir):
    contest, user, submission, rating, problem, lang = row
    return Sample(contest, user, submission, float(rating),
                  data_dir / contest / user / f'{submission}.txt', problem, lang)


def save_cached_groups(path, groups, meta=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {split: [serial_sample(s) for s in groups[split]] for split in SPLITS}
    if meta is not None:
        payload["_meta"] = meta
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')),
                   encoding='utf-8')
    tmp.replace(path)


def load_cached_groups(path, data_dir):
    raw = json.loads(path.read_text(encoding='utf-8'))
    return {split: [unserial_sample(s, data_dir) for s in raw[split]] for split in SPLITS}


def build_language_groups(manifest, split, manifest_sha, split_sha, data_dir,
                          artifacts, languages, cfg):
    sizes = sorted({int(x) for x in cfg['train_sizes']})
    if not sizes or min(sizes) < 1:
        raise ValueError('train_sizes must be a nonempty list of positive integers')
    max_train = sizes[-1]
    valid_cap = int(cfg['caps']['valid'])
    test_cap = int(cfg['caps']['test'])
    seed = int(cfg.get('selection_seed', 42))
    default_factor = int(cfg.get('candidate_factor', 8))
    factors = {lang: int(cfg.get('candidate_factors', {}).get(lang, default_factor))
               for lang in languages}
    if min(valid_cap, test_cap, *factors.values()) < 1:
        raise ValueError('caps and candidate factors must be positive')
    base = artifacts / 'language_size_study'
    found, missing = {}, {}
    for lang in languages:
        key = selection_cache_key(manifest_sha, split_sha, lang, max_train,
                                  valid_cap, test_cap, factors[lang], seed)
        cache_path = base / f'pool_{lang}_{key}.json'
        if cache_path.exists():
            print(f'REUSE selection: {cache_path}', flush=True)
            found[lang] = load_cached_groups(cache_path, data_dir)
        else:
            missing[lang] = (key, cache_path)
    # Reuse a previously selected larger pool when running a smaller-size trial.
    # This avoids another expensive scan of the compact 1.4M-submission manifest.
    for lang, (_key, desired_path) in list(missing.items()):
        for other in sorted(base.glob(f'pool_{lang}_*.json')):
            try:
                raw = json.loads(other.read_text(encoding='utf-8'))
                meta = raw.get('_meta', {})
                if (meta.get('manifest_sha') == manifest_sha
                        and meta.get('split_sha') == split_sha
                        and meta.get('seed') == seed
                        and meta.get('factor') == factors[lang]
                        and len(raw.get('train', [])) >= max_train
                        and len(raw.get('valid', [])) >= valid_cap
                        and len(raw.get('test', [])) >= test_cap):
                    print(f'REUSE larger selection: {other}', flush=True)
                    found[lang] = load_cached_groups(other, data_dir)
                    del missing[lang]
                    break
            except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError):
                continue
    if missing:
        print('Building language pools once from the existing manifest. '
              'The first scan may take time; future runs reuse the cache.', flush=True)
        datasets = {
            lang: {'languages': [lang], 'require_ast': True,
                   'caps': {'train': max_train, 'valid': valid_cap, 'test': test_cap},
                   'candidate_factor': factors[lang]}
            for lang in missing
        }
        pools = candidate_pools(manifest, data_dir, split, datasets, seed)
        for lang, (_, path) in missing.items():
            groups, excluded = select_dataset(lang, datasets[lang], pools)
            print(f'POOL {lang}: { {s:len(groups[s]) for s in SPLITS} }; '
                  f'rejected candidate count={excluded}', flush=True)
            save_cached_groups(path, groups, meta={
                'manifest_sha': manifest_sha, 'split_sha': split_sha,
                'lang': lang, 'max_train': max_train,
                'valid_cap': valid_cap, 'test_cap': test_cap,
                'factor': factors[lang], 'seed': seed
            })
            found[lang] = groups
    return found


def verify_groups(groups, split):
    """User split verification and only sampled file-path checks."""
    allowed = {s: set(split[s]) for s in SPLITS}
    for sp in SPLITS:
        seen = set()
        for x in groups[sp]:
            if x.user not in allowed[sp]:
                raise ValueError(f'User leakage: {x.user} appears in wrong split {sp}')
            if x.sample_id in seen:
                raise ValueError(f'Duplicate selected submission: {x.sample_id}')
            seen.add(x.sample_id)
            if not x.path.is_file():
                raise FileNotFoundError(f'Source missing: {x.path}')


def dataset_identity(manifest_sha, split_sha, groups):
    return dataset_hash(manifest_sha, split_sha, sample_fingerprints(groups))


def grouped_sizes(lang, full, sizes, valid_cap, test_cap):
    """Fixed valid/test, and nested training samples for each sample-size condition."""
    test = full['test'][:test_cap]
    valid = full['valid'][:valid_cap]
    for n in sorted(set(sizes)):
        if len(full['train']) >= n and len(test) == test_cap and len(valid) == valid_cap:
            yield n, {'train': full['train'][:n], 'valid': valid, 'test': test}
        else:
            print(f'SKIP {lang} n={n}: available train={len(full["train"])} '
                  f'valid={len(valid)} test={len(test)} (no silent downsizing)', flush=True)


def profile_lengths(groups, languages, models, profile_caps, output_dir):
    """Token lengths without truncation, for precisely the selected submissions."""
    from transformers import AutoTokenizer
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for lang in languages:
        if lang not in groups:
            continue
        records = [(sp, s) for sp in SPLITS
                   for s in groups[lang][sp][:int(profile_caps.get(sp, 0))]]
        if not records:
            continue
        for model in models:
            pretrained = model['pretrained']
            print(f'TOKEN PROFILE {lang} / {model["name"]}: {len(records)} codes', flush=True)
            tokenizer = AutoTokenizer.from_pretrained(pretrained, use_fast=True)
            lengths = []
            # Batch tokenizer calls are faster than per-submission calls.
            # Keep batch size small because full source files can be large.
            for i in range(0, len(records), 16):
                part = records[i:i + 16]
                texts = [s.source() for _, s in part]
                encoded = tokenizer(texts, truncation=False, padding=False,
                                    add_special_tokens=True,
                                    return_attention_mask=False)
                lengths.extend(len(ids) for ids in encoded['input_ids'])
            lengths_sorted = sorted(lengths)
            n = len(lengths_sorted)
            def percentile(p):
                return lengths_sorted[min(n - 1, math.ceil(p * n) - 1)]
            row = {
                'language': lang, 'model': model['name'],
                'tokenizer': pretrained, 'samples': n,
                'mean_tokens': round(statistics.mean(lengths_sorted), 1),
                'median_tokens': statistics.median(lengths_sorted),
                'p90_tokens': percentile(.90), 'p95_tokens': percentile(.95),
                'p99_tokens': percentile(.99), 'max_tokens': lengths_sorted[-1],
            }
            for limit in (128, 256, 512):
                row[f'over_{limit}_count'] = sum(x > limit for x in lengths_sorted)
                row[f'over_{limit}_pct'] = round(100 * row[f'over_{limit}_count'] / n, 2)
            all_rows.append(row)
            # Empirical CDF: see what fraction would be truncated at 256/512.
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.plot(lengths_sorted, [100 * (i+1)/n for i in range(n)])
                for threshold in (256, 512):
                    ax.axvline(threshold, linestyle='--', linewidth=1.4,
                               label=f'{threshold}-token limit')
                ax.set_xscale('log')
                ax.set_xlim(left=1)
                ax.set_ylim(0, 100)
                ax.set_title(f'Token length CDF | {lang} | {model["name"]}')
                ax.set_xlabel('Number of tokens (including special tokens; log scale)')
                ax.set_ylabel('Percentage of submissions <= length (%)')
                ax.legend(loc='lower right')
                fig.tight_layout()
                fig.savefig(output_dir / f'token_length_cdf_{lang}_{model["name"]}.png', dpi=150)
                plt.close(fig)
            except ImportError:
                pass  # CSV reporting still works without matplotlib.
            lengths_path = output_dir / f'token_lengths_{lang}_{model["name"]}.csv'
            with lengths_path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['split', 'sample_id', 'tokens_with_special_tokens'])
                writer.writerows((sp, s.sample_id, length)
                                 for (sp, s), length in zip(records, lengths))
            del tokenizer
            gc.collect()
    if all_rows:
        summary = output_dir / 'token_length_summary.csv'
        # Profile C++ and Python separately without losing previously measured rows.
        if summary.is_file():
            with summary.open(newline='', encoding='utf-8-sig') as stream:
                previous = list(csv.DictReader(stream))
            merged = {(r['language'], r['model']): r for r in previous}
            merged.update({(r['language'], r['model']): r for r in all_rows})
            all_rows = list(merged.values())
        with summary.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f'TOKEN REPORT: {summary}', flush=True)
    return all_rows


def completed_run(output, name, dataset_id, exp, settings):
    """Skip only when the dataset, model, and *every* configured parameter match."""
    expected = study_settings(exp, settings)
    for path, info in regression_runs(output, name):
        if (info.get("status") != "completed" or info.get("dataset_id") != dataset_id
                or info.get("model") != exp["model"] or not (path / "metrics.json").is_file()):
            continue
        old = info.get("training_config")
        if not isinstance(old, dict):
            continue
        # Older runs omitted the loss when it was the default. Never infer a
        # missing objective from the new request or ignore a removed override.
        previous = dict(old)
        if "loss" not in previous and info.get("loss"):
            previous["loss"] = info.get("loss_config", info["loss"])
        try:
            actual = study_settings({"name": exp["name"], "model": exp["model"]}, previous)
        except (TypeError, ValueError):
            continue
        if (actual == expected and info.get("representation", representation_name(actual))
                == representation_name(expected)):
            return path
    return None


def cleanup_checkpoints(run_dir):
    """Keep best checkpoint for restore. Do this ONLY after successful evaluation."""
    # AST-MLP saves its best estimator as model.joblib, unlike BERT .pt files.
    if (run_dir / 'best_epoch.txt').is_file() and (run_dir / 'model.joblib').is_file():
        removed = 0
        for p in (run_dir / 'checkpoints').glob('epoch_*.joblib'):
            p.unlink()
            removed += 1
        if removed:
            print(f'CHECKPOINTS: kept AST-MLP model.joblib; removed {removed} snapshots', flush=True)
    best_file = run_dir / 'best' / 'best_epoch.txt'
    if not best_file.is_file():
        return
    best = int(best_file.read_text(encoding='utf-8').strip())
    directory = run_dir / 'checkpoints'
    best_path = directory / f'epoch_{best:03d}.pt'
    if not best_path.is_file():
        raise FileNotFoundError(f'Missing best checkpoint: {best_path}')
    removed = 0
    for p in directory.glob('epoch_*.pt'):
        if p != best_path:
            p.unlink()
            removed += 1
    print(f'CHECKPOINTS: kept best epoch {best}; removed {removed} others', flush=True)


def models_for(cfg, requested=None):
    exps = cfg['models']
    if requested:
        exps = [m for m in exps if m['name'] in set(requested)]
        if set(requested) - {m['name'] for m in exps}:
            raise ValueError(f'Unknown models: {set(requested) - {m["name"] for m in exps}}')
    if not exps:
        raise ValueError('No models selected')
    return exps


def estimate_hours(conditions, models, cfg):
    # 2026-11-14 measured 750 batches in ~165-170s; validation added separately.
    seconds = 0.0
    train_cfg = cfg.get('training', {})
    for _lang, size, _groups in conditions:
        for m in models:
            typ = m['model']
            if typ in ('bert', 'codebert'):
                batch = int(train_cfg[typ].get('batch_size', 8))
                ep = int(train_cfg[typ]['epochs'])
                seconds += math.ceil(size / batch) * ep * float(cfg.get('seconds_per_batch', .23))
                seconds += ep * float(cfg.get('validation_seconds_per_epoch', 20))
    seconds *= float(cfg.get('time_safety_factor', 1.35))
    seconds += len(conditions) * float(cfg.get('classical_overhead_minutes', 5)) * 60
    return seconds / 3600


def main(argv=None):
    parser = argparse.ArgumentParser(description='Language-specific AtCoder sample-size/token-length study')
    parser.add_argument('--config', default='configs/language_size_study.yaml')
    parser.add_argument('--manifest', help='Exact 100-contest manifest (optional auto-discovery)')
    parser.add_argument('--split-file', help='Matching user split')
    parser.add_argument('--data-dir', help='Override original source-code directory')
    parser.add_argument('--languages', nargs='+', choices=('cpp', 'python'))
    parser.add_argument('--sizes', type=int, nargs='+', help='Train sample counts')
    parser.add_argument('--models', nargs='+', help='Run selected model names')
    parser.add_argument('--epochs', type=int, help='Fixed neural epochs, no early stopping')
    parser.add_argument('--max-length', type=int, choices=(256, 512), help='Transformer max tokens')
    parser.add_argument("--loss", choices=("mse", "mae", "huber"), help="Transformer regression loss")
    parser.add_argument("--delta", type=float, help="Huber threshold in standardized units")
    parser.add_argument('--dry-run', action='store_true', help='Select samples/plan without model training')
    parser.add_argument('--profile-only', action='store_true', help='Token audit, no training')
    parser.add_argument('--skip-profile', action='store_true', help='Skip token audit')
    parser.add_argument('--keep-all-checkpoints', action='store_true')
    parser.add_argument('--force-retrain', action='store_true')
    args = parser.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = read_yaml(cfg_path)
    root = cfg_path.parent.parent
    artifacts = root / cfg.get('artifacts_dir', 'artifacts')
    output = root / cfg.get('outputs_dir', 'outputs')
    data_dir = resolve_data_dir(root, cfg, args.data_dir)
    first = int(cfg.get('contest_first', 50))
    last = int(cfg.get('contest_last', 149))
    if (first, last) != (50, 149):
        print(f'NOTE: configured contest range abc{first:03d}..abc{last:03d}', flush=True)
    manifest_path, split_path, msha, ssha = select_manifest_pair(
        artifacts, first, last, args.manifest, args.split_file)
    split = load_split(split_path)
    languages = args.languages or cfg.get('languages', ['cpp'])
    if any(l not in ('cpp', 'python') for l in languages):
        raise ValueError('Supported language selections: cpp, python')
    sizes = sorted(set(args.sizes or cfg['train_sizes']))
    cfg['train_sizes'] = sizes
    if args.epochs:
        for t in ('bert', 'codebert', 'ast_mlp'):
            cfg['training'].setdefault(t, {})['epochs'] = args.epochs
    if args.max_length:
        for t in ('bert', 'codebert'):
            cfg['training'][t]['max_length'] = args.max_length
    for t in ('bert', 'codebert', 'ast_mlp'):
        if int(cfg['training'][t]['epochs']) < 1:
            raise ValueError('epochs must be >= 1')
    selected_models = models_for(cfg, args.models)
    if args.delta is not None and args.loss != "huber":
        parser.error("--delta requires --loss huber")
    if args.loss:
        if not any(e["model"] in ("bert", "codebert") for e in selected_models):
            parser.error("--loss requires a BERT or CodeBERT model")
        for exp in selected_models:
            if exp["model"] in ("bert", "codebert"):
                spec = {"name": args.loss}
                if args.delta is not None:
                    spec["delta"] = args.delta
                exp.setdefault("training", {})["loss"] = spec
    for exp in selected_models:
        trial = {**cfg["training"].get(exp["model"], {}), **exp.get("training", {})}
        study_settings(exp, trial)  # validate before sample loading or tokenization

    print(f'CONTESTS: abc{first:03d}..abc{last:03d} ({last-first+1} contests)', flush=True)
    print(f'REUSE manifest: {manifest_path}', flush=True)
    print(f'REUSE user split: {split_path}', flush=True)
    print(f'LANGUAGES: {languages}, TRAIN SIZES: {sizes}', flush=True)
    all_groups = build_language_groups(manifest_path, split, msha, ssha,
                                       data_dir, artifacts, languages, cfg)
    prepared = []
    for lang in languages:
        groups = all_groups[lang]
        verify_groups(groups, split)
        print(f'LANGUAGE {lang} usable: { {s:len(groups[s]) for s in SPLITS} }', flush=True)
        for n, small in grouped_sizes(lang, groups, sizes, int(cfg['caps']['valid']),
                                      int(cfg['caps']['test'])):
            dsid = dataset_identity(msha, ssha, small)
            selection_path = (artifacts / 'language_size_study' /
                              f'selection_{lang}_{n}_{dsid[:12]}.json')
            if not selection_path.exists():
                write_selection(selection_path, small)
            else:
                stored = json.loads(selection_path.read_text(encoding='utf-8'))
                if any(stored[s] != [v.sample_id for v in small[s]] for s in SPLITS):
                    raise ValueError(f'Cached selection mismatch: {selection_path}')
            prepared.append((lang, n, small, dsid, selection_path))
            print(f'CONDITION {lang} / train {n} / valid {len(small["valid"])} / '
                  f'test {len(small["test"])} | dataset_id={dsid[:12]}', flush=True)
    if not prepared:
        raise ValueError('No feasible conditions. Increase candidate_factor or lower train_sizes.')
    duration = estimate_hours([(l, n, g) for l, n, g, _, _ in prepared], selected_models, cfg)
    print(f'ESTIMATE: {duration:.1f} h for selected models (heuristic; not a deadline)', flush=True)
    if args.dry_run:
        print('DRY RUN: no tokenization or training started.', flush=True)
        return []

    if not args.skip_profile:
        tokens = [{'name': t, 'pretrained': cfg['training'][t]['pretrained']}
                  for t in ('bert', 'codebert')]
        profile_lengths(all_groups, languages, tokens, cfg.get('profile_caps', {}),
                        comparison_dir(output, "token_profile"))
    if args.profile_only:
        print('PROFILE ONLY: no training started.', flush=True)
        return []

    model_run_dirs = []
    failures = []
    summary_file = comparison_dir(output, "language_size") / "comparison.csv"
    contest_names = [f'abc{n:03d}' for n in range(first, last+1)]
    for lang, n, groups, dsid, selection_path in prepared:
        for exp in selected_models:
            settings = {'seed': int(cfg.get('selection_seed', 42)),
                        **cfg.get('training', {}).get(exp['model'], {})}
            settings.update(exp.get('training', {}))
            settings['early_stopping'] = False
            model_type = exp['model']
            if model_type in ('bert', 'codebert'):
                suffix = f'L{int(settings["max_length"])}'
            else:
                suffix = 'base'
            dataset_name = f'study_{lang}_n{n}_{suffix}'
            run_name = f'{dataset_name}__{exp["name"]}'
            prior = None if args.force_retrain else completed_run(
                output, run_name, dsid, exp, settings)
            try:
                if prior:
                    print(f'SKIP completed: {prior}', flush=True)
                    run_dir = prior
                else:
                    print(f'START {lang} / train {n} / {exp["name"]} / {suffix}', flush=True)
                    run_dir = run_one(
                        output=output, dataset_name=dataset_name, groups=groups,
                        selection_file=selection_path, manifest_path=manifest_path,
                        split_path=split_path, dataset_id=dsid, exp=exp,
                        settings=settings, contests_used=contest_names,
                        split_seed=split.get('seed'),
                        caps={'train': n, 'valid': len(groups['valid']),
                              'test': len(groups['test'])})
                if prior is None and not args.keep_all_checkpoints:
                    cleanup_checkpoints(run_dir)
                model_run_dirs.append(run_dir)
                write_summary(summary_file, model_run_dirs)
            except Exception as exc:
                failures.append(f'{lang}/n{n}/{exp["name"]}: {type(exc).__name__}: {exc}')
                print(f'FAILED: {failures[-1]}', flush=True)
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    print(f'COMPLETE: {summary_file}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} experiment(s) failed; completed runs were saved:\n'
                           + '\n'.join(failures))
    return model_run_dirs


if __name__ == '__main__':
    main()
