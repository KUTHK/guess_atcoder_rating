"""CodeBERT regression of continuous AtCoder Rating: C++ 20,000 training samples.

Reuses existing immutable study dataset/run_info + sample_ids_file; does not
regenerate manifest, split users, or scrape submissions. Trains fixed epochs,
optimizes relative MAE directly via backpropagation and selects checkpoint
by *Validation relative MAE to train-median baseline*.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from src.common.studies import selection_id
from src.common.run_layout import make_run_dir, tracked_run
from src.common.sample_filter import sample_fingerprints

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import yaml

# Existing code re-used verbatim; modules are provided by prior clustering patch.
from src.cluster import code_dir, fetch_records
from src.cluster_sizes import load_reference

SPLITS = ('train', 'valid', 'test')
TRAIN_SIZE = 20000
EXPERIMENT = 'study_cpp_n20000_L256__codebert_raw'
EXPECTED_DATASET = '62b32619173989663873be7fb1d89c287c14b9bacc7f341b410b9c2f169e82f4'


def rating_metrics(actual, predicted, train_median):
    """RMAE is model MAE / MAE of constant train-median forecast on same split.

    This is NOT mean(|error / actual|) (MAPE). Undefined if baseline MAE=0.
    """
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError('Actual/predicted must be equally shaped, nonempty 1-D arrays')
    if not (np.isfinite(y).all() and np.isfinite(p).all() and np.isfinite(train_median)):
        raise ValueError('Ratings, predictions, and train median must be finite')
    mae = float(np.mean(np.abs(y - p)))
    baseline = float(np.mean(np.abs(y - train_median)))
    if baseline <= 0:
        raise ValueError('RMAE undefined: train-median baseline MAE is 0 on this split')
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    # Suppress constant correlation warnings by returning null.
    if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0:
        spearman = float(spearmanr(y, p).statistic)
        if not np.isfinite(spearman):
            spearman = None
    else:
        spearman = None
    return {'mae': mae, 'rmae': mae / baseline, 'baseline_mae': baseline,
            'rmse': rmse, 'spearman': spearman, 'samples': len(y)}


class RelativeMAELoss(nn.Module):
    """Optimize global Train-baseline-normalized MAE, not MSE.

    Model outputs and training targets are z=(Rating-train_mean)/train_std.
    Our *training* objective, with a denominator fixed before training, is

      L = mean(abs(z_pred-z_true)) * (train_std / train_baseline_MAE)
        = mean(abs(Rating_pred-Rating_true)) / train_baseline_MAE.

    The baseline is the constant Train Rating median. Using a fixed Train
    denominator prevents Validation/Test labels (or per-minibatch statistics)
    from influencing the gradient normalization.
    """

    def __init__(self, train_rating_std, train_baseline_mae):
        super().__init__()
        std = float(train_rating_std)
        baseline = float(train_baseline_mae)
        if not (np.isfinite(std) and np.isfinite(baseline) and std > 0 and baseline > 0):
            raise ValueError('Train rating std and baseline MAE must both be positive and finite')
        self.register_buffer('scale', torch.tensor(std / baseline, dtype=torch.float32))

    def forward(self, predicted_standardized, actual_standardized):
        if predicted_standardized.shape != actual_standardized.shape:
            raise ValueError('Model and target dimensions must match; no implicit broadcasting')
        if predicted_standardized.numel() < 1:
            raise ValueError('RMAE requires at least one sample')
        return (predicted_standardized.float() - actual_standardized.float()).abs().mean() * self.scale


def fetch_fixed_study(project, cfg, reference=None, data_dir=None):
    length = int(cfg['max_length'])
    if length != 256:
        raise ValueError('This fixed C++20k study expects max_length: 256')
    ref = load_reference(project, TRAIN_SIZE, length, reference)
    expected = cfg.get('expected_dataset_id', EXPECTED_DATASET)
    if expected and ref['dataset_id'] != expected:
        raise ValueError(f'Dataset ID mismatch; expected {expected}, got {ref["dataset_id"]}. '
                         'This would be a different dataset. To intentionally use a new dataset, '
                         'update expected_dataset_id in your config.')
    ids = ref['ids']
    sizes = cfg.get('expected_counts', {'train': 20000, 'valid': 800, 'test': 800})
    for name in SPLITS:
        if len(ids[name]) != int(sizes[name]):
            raise ValueError(f'{name}: expected {sizes[name]} samples, got {len(ids[name])}')
    # Avoid sharing users across splits even if submissions differ.
    users_by_split = {}
    for name in SPLITS:
        if len(set(ids[name])) != len(ids[name]):
            raise ValueError(f'Duplicate sample IDs in {name}')
        for sid in ids[name]:
            parts = sid.split('/')
            if len(parts) != 3:
                raise ValueError(f'Unexpected sample ID: {sid}')
            user_id = parts[1]
            other = users_by_split.setdefault(user_id, name)
            if other != name:
                raise ValueError(f'User {user_id!r} crosses {other} and {name}')
    path = code_dir(project, cfg, data_dir)
    records = fetch_records(ref['manifest'], ids, path)
    for name in SPLITS:
        original_rows = records[name]
        by_id = {r['sample_id']: r for r in original_rows}
        if len(by_id) != len(original_rows) or set(by_id) != set(ids[name]):
            raise ValueError(f'Duplicate or missing selected records in {name}')
        records[name] = [by_id[sid] for sid in ids[name]]
        for r in records[name]:
            if 'c++' not in str(r['language']).lower():
                raise ValueError(f'Non-C++ sample: {r["sample_id"]}: {r["language"]}')
            rating = float(r['rating'])
            if not np.isfinite(rating) or rating < 0:
                raise ValueError(f'Invalid Rating: {r["sample_id"]}: {rating}')
    return ref, records, path


def label_stats(records):
    labels = {name: np.asarray([r['rating'] for r in records[name]], dtype=np.float64)
              for name in SPLITS}
    mean, std = float(labels['train'].mean()), float(labels['train'].std())
    median = float(np.median(labels['train']))
    if std <= 0:
        raise ValueError('Train Rating standard deviation must be positive')
    return labels, mean, std, median


class CodeDataset(Dataset):
    def __init__(self, records, tokenizer, normalized_targets, max_length):
        texts = [r['path'].read_text(encoding='utf-8', errors='replace') for r in records]
        encodings = tokenizer(texts, truncation=True, max_length=max_length,
                              padding=False, return_attention_mask=True)
        if len(encodings['input_ids']) != len(normalized_targets):
            raise RuntimeError('Tokenizer returned an unexpected number of examples')
        self.tokens = [{key: encodings[key][i] for key in encodings}
                       for i in range(len(records))]
        self.targets = np.asarray(normalized_targets, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.tokens[i], float(self.targets[i])


def plot_history(df, dest):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axs[0].plot(df.epoch, df.train_loss, label='Train RMAE loss (Train denominator)')
    axs[0].plot(df.epoch, df.valid_loss, label='Validation RMAE (Validation denominator)')
    axs[0].axhline(1, color='gray', ls='--', label='Constant-median baseline = 1')
    axs[0].set(xlabel='Epoch', ylabel='Relative MAE', title='Optimization objective')
    axs[1].plot(df.epoch, df.valid_mae, label='Validation MAE')
    axs[1].set(xlabel='Epoch', ylabel='Rating points', title='Validation MAE')
    axs[2].plot(df.epoch, df.valid_rmse, label='Validation RMSE')
    axs[2].set(xlabel='Epoch', ylabel='Rating points', title='Validation RMSE')
    for ax in axs:
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(dest / 'learning_curves.png', dpi=155)
    plt.close(fig)


def plot_test(y, pred, dest):
    fig, ax = plt.subplots(figsize=(6.8, 6.2), constrained_layout=True)
    ax.scatter(y, pred, s=12, alpha=.45)
    limit = max(float(np.max(y)), float(np.max(pred)), 100)
    lower = min(float(np.min(y)), float(np.min(pred)), 0)
    ax.plot([lower, limit], [lower, limit], ls='--', color='gray')
    ax.set(xlabel='Actual AtCoder Rating', ylabel='Predicted Rating',
           title='CodeBERT regression — C++ 20k, Test')
    ax.grid(alpha=.2)
    fig.savefig(dest / 'rating_scatter.png', dpi=155)
    plt.close(fig)


def _collect_predictions(net, loader, dev, normalizer):
    net.eval()
    arr = []
    with torch.inference_mode():
        for batch, _ in loader:
            b = {k: t.to(dev) for k, t in batch.items()}
            pred = net(b).float().cpu().numpy()
            arr.extend(pred)
    mean, std = normalizer
    return np.asarray(arr, dtype=np.float64) * std + mean


def train(ref, records, cfg, output):
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

    train_cfg = cfg['training']
    epochs, bs = int(train_cfg['epochs']), int(train_cfg['batch_size'])
    max_length, seed = int(cfg['max_length']), int(cfg['seed'])
    if epochs < 1 or bs < 1:
        raise ValueError('epochs and batch_size must be positive')
    if train_cfg.get('early_stopping', False):
        raise ValueError('Early stopping is disabled for the fixed-epoch comparison')
    if train_cfg.get('objective', 'relative_mae_to_train_median_baseline') != 'relative_mae_to_train_median_baseline':
        raise ValueError('Only RMAE optimization is supported by this experiment')
    if train_cfg['pretrained'] != 'microsoft/codebert-base':
        raise ValueError('This experiment must use microsoft/codebert-base')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() and train_cfg.get('device', 'auto') != 'cpu'
                       else 'cpu')
    labels, mean, std, median = label_stats(records)
    train_baseline_mae = float(np.mean(np.abs(labels['train'] - median)))
    # Denominator used for gradients MUST be computed from Train only.
    if not np.isfinite(train_baseline_mae) or train_baseline_mae <= 0:
        raise ValueError('Cannot train with RMAE: Train median baseline MAE is zero')
    baseline_metrics = {s: rating_metrics(labels[s], np.full_like(labels[s], median), median)
                        for s in ('valid', 'test')}
    tokenizer = AutoTokenizer.from_pretrained(train_cfg['pretrained'], use_fast=True)
    datasets = {s: CodeDataset(records[s], tokenizer, (labels[s] - mean) / std, max_length)
                for s in SPLITS}

    def collate(samples):
        tokens, label = zip(*samples)
        return (tokenizer.pad(list(tokens), padding=True, return_tensors='pt'),
                torch.tensor(label, dtype=torch.float32))

    loaders = {s: DataLoader(datasets[s], batch_size=bs, shuffle=(s == 'train'),
                            collate_fn=collate, num_workers=0,
                            generator=torch.Generator().manual_seed(seed) if s == 'train' else None)
               for s in SPLITS}

    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(train_cfg['pretrained'])
            self.dropout = nn.Dropout(float(train_cfg.get('dropout', .1)))
            self.head = nn.Linear(self.encoder.config.hidden_size, 1)

        def forward(self, data):
            hidden = self.encoder(**data).last_hidden_state[:, 0, :]
            return self.head(self.dropout(hidden)).squeeze(-1)

    net = Regressor().to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=float(train_cfg['lr']),
                                  weight_decay=float(train_cfg['weight_decay']))
    steps = len(loaders['train']) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,
             num_warmup_steps=int(steps * float(train_cfg.get('warmup_ratio', .06))),
             num_training_steps=steps)
    use_amp = dev.type == 'cuda' and bool(train_cfg.get('fp16', False))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    # This actual differentiable loss is backpropagated at EVERY optimizer step.
    # Training RMAE denominator is constant across all mini-batches.
    loss_fn = RelativeMAELoss(std, train_baseline_mae).to(dev)
    history = []
    best_rmae, best_epoch = np.inf, None
    started = time.monotonic()

    for epoch in range(1, epochs + 1):
        net.train()
        total_loss, count = 0., 0
        for batch, target in loaders['train']:
            x = {k: v.to(dev) for k, v in batch.items()}
            target = target.to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                pred = net(x)
                loss = loss_fn(pred.float(), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.detach()) * len(target)
            count += len(target)
        valid_pred = _collect_predictions(net, loaders['valid'], dev, (mean, std))
        score = rating_metrics(labels['valid'], valid_pred, median)
        # Validation is reported as RMAE relative to the SAME Train-median
        # predictor, evaluated on Validation. It does not affect gradients.
        valid_loss = score['rmae']
        row = {'epoch': epoch, 'train_loss': total_loss / count, 'valid_loss': valid_loss,
               'train_rmae': total_loss / count,
               'valid_mae': score['mae'], 'valid_rmae': score['rmae'],
               'valid_rmse': score['rmse'], 'valid_spearman': score['spearman']}
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False, encoding='utf-8-sig')
        plot_history(pd.DataFrame(history), output)
        if score['rmae'] < best_rmae:
            best_rmae, best_epoch = score['rmae'], epoch
            # Only best checkpoint (25 full epochs; no early stopping).
            torch.save(net.state_dict(), output / 'best_model.pt')
            (output / 'best_validation_metrics.json').write_text(
                json.dumps({'epoch': epoch, **score}, indent=2), encoding='utf-8')
        print(f'Epoch {epoch:2d}/{epochs}: train_RMAE_loss={total_loss/count:.4f} '
              f'valid_MAE={score["mae"]:.2f} valid_RMAE={score["rmae"]:.4f} '
              f'(best epoch={best_epoch}, best RMAE={best_rmae:.4f})', flush=True)

    state = torch.load(output / 'best_model.pt', map_location=dev, weights_only=True)
    net.load_state_dict(state)
    test_pred = _collect_predictions(net, loaders['test'], dev, (mean, std))
    test_metrics = rating_metrics(labels['test'], test_pred, median)
    pred_rows = pd.DataFrame({
        'sample_id': [r['sample_id'] for r in records['test']],
        'user_id': [r['user_id'] for r in records['test']],
        'problem_id': [r['problem_id'] for r in records['test']],
        'actual_rating': labels['test'], 'predicted_rating': test_pred,
        'absolute_error': np.abs(labels['test'] - test_pred),
    })
    pred_rows.to_csv(output / 'predictions.csv', index=False, encoding='utf-8-sig')
    plot_test(labels['test'], test_pred, output)
    meta = {
        'test_metrics': test_metrics, 'validation_best_epoch': best_epoch,
        'validation_best_rmae': best_rmae, 'epochs_completed': epochs,
        'early_stopping': False, 'train_rating_mean': mean, 'train_rating_std': std,
        'train_rating_median_baseline': median,
        'train_baseline_mae_for_training_loss': train_baseline_mae,
        'validation_baseline_metrics': baseline_metrics['valid'],
        'test_baseline_metrics': baseline_metrics['test'],
        'model': train_cfg['pretrained'], 'device': str(dev),
        'objective': 'RMAE of continuous Rating, backpropagated every training batch',
        'checkpoint_selection': 'minimum Validation RMAE',
        'loss_formula': 'mean(abs(predicted_rating - true_rating)) / mean_train(abs(train_rating - train_median))',
        'rmae_definition': 'MAE(model, split)/MAE(constant Train-median, same split)',
        'elapsed_seconds': round(time.monotonic() - started, 2),
    }
    (output / 'metrics.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'FINISHED: Test MAE={test_metrics["mae"]:.2f}, '
          f'RMAE={test_metrics["rmae"]:.4f}, RMSE={test_metrics["rmse"]:.2f}, '
          f'Spearman={test_metrics["spearman"]}, epoch={best_epoch}', flush=True)
    return meta


def run(config='configs/codebert_cpp20000_rmae.yaml', run_dir=None, data_dir=None,
        output_dir=None, check_only=False):
    config_file = Path(config).expanduser().resolve()
    project = config_file.parent.parent
    cfg = yaml.safe_load(config_file.read_text(encoding='utf-8-sig'))
    ref, records, root = fetch_fixed_study(project, cfg, run_dir, data_dir)
    labels, mean, std, median = label_stats(records)
    print(f'REFERENCE: {ref["run_dir"]}', flush=True)
    print(f'DATASET ID: {ref["dataset_id"]} | data dir: {root}', flush=True)
    for s in SPLITS:
        v = labels[s]
        print(f'  {s}: N={len(v)}, rating median={np.median(v):.1f}, mean={np.mean(v):.1f}, '
              f'gray<400={np.sum(v < 400)}', flush=True)
    print('EVALUATION: relative MAE = model MAE / Train-median baseline MAE')
    print(f"TRAIN: RMAE, {cfg['training']['epochs']} fixed epochs, best Validation RMAE", flush=True)
    if check_only:
        print('CHECK ONLY: no source code tokenization, no model training, no output files')
        return None
    layout = {}
    if output_dir:
        dest = Path(output_dir).expanduser().resolve()
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f'Output folder must be empty or new: {dest}')
        dest.mkdir(parents=True, exist_ok=True)
    else:
        dest, layout = make_run_dir(
            project / "outputs", dataset_id=selection_id(records, ref["dataset_id"]),
            label=f"study_cpp_n{TRAIN_SIZE}", experiment={"model": "codebert", "representation": "raw"},
            cfg=cfg["training"], fixed_loss="rmae")
    metadata = {'input': 'C++ raw source', 'task': 'continuous AtCoder Rating regression',
                'reference': ref['run_dir'], 'dataset_id': ref['dataset_id'],
                'manifest': str(ref['manifest']), 'selection': str(ref['selection']),
                'reference_ids_sha256': {s: hashlib.sha256('\n'.join(ref['ids'][s]).encode()).hexdigest()
                                         for s in SPLITS},
                'counts': {s: len(ref['ids'][s]) for s in SPLITS},
                'config': cfg, 'training_status': 'started'}
    metadata.update(layout, experiment="codebert_cpp20000_rmae",
                    sample_fingerprints=sample_fingerprints(records), samples=metadata["counts"],
                    training_config=cfg["training"], training_seed=cfg.get("seed", 42))
    with tracked_run(None if output_dir else project / "outputs", dest, metadata, cfg):
        try:
            meta = train(ref, records, cfg, dest)
            metadata["test_metrics"] = meta["test_metrics"]
            metadata["training_status"] = "completed"
        except BaseException:
            metadata["training_status"] = "failed"
            raise
    print(f'RESULTS: {dest}', flush=True)
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description='C++20k CodeBERT Rating regression with rMAE evaluation')
    p.add_argument('--config', default='configs/codebert_cpp20000_rmae.yaml')
    p.add_argument('--run-dir', default=None, help='Existing completed C++20k study run folder')
    p.add_argument('--data-dir', default=None, help='Override raw AtCoder data directory')
    p.add_argument('--output-dir', default=None)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args(argv)
    run(config=args.config, run_dir=args.run_dir, data_dir=args.data_dir,
        output_dir=args.output_dir, check_only=args.check_only)


if __name__ == '__main__':
    main()
