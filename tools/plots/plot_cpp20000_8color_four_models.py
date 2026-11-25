#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare 4 supervised 8-color classifiers on the *same* C++ 20k Test split.

Models:
  BERT, CodeBERT, raw-code TF-IDF/SVD Random Forest,
  raw-code TF-IDF/SVD Logistic Regression.

Reads EXISTING classification predictions; no retraining is performed.

Examples:
  python plot_cpp20000_8color_four_models.py --source analysis_results.zip
  python plot_cpp20000_8color_four_models.py --source .
  python plot_cpp20000_8color_four_models.py --source . --out plots/my_comparison
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise SystemExit('Install required packages: python -m pip install numpy matplotlib') from exc

COLORS = ('Gray', 'Brown', 'Green', 'Cyan', 'Blue', 'Yellow', 'Orange', 'Red')
MODEL_SPECS = (
    ('bert', 'BERT', '#3978b7'),
    ('codebert', 'CodeBERT', '#15a187'),
    ('random_forest', 'Random Forest', '#d78a31'),
    ('tfidf_logreg', 'Logistic Regression', '#9966bc'),
)
CLASS_BASE = 'outputs/color_classification'
RF_BASE = 'outputs/color_raw_rf_cpp20000'
EXPECTED_TRAIN, EXPECTED_TEST = 20000, 800


class DataSource:
    """Read exported results in a ZIP (even with Windows-style names) or directory."""

    def __init__(self, path: Path):
        self.path = path.resolve()
        self.archive = None
        self.index: dict[str, Any] = {}
        if self.path.is_file() and self.path.suffix.lower() == '.zip':
            self.archive = zipfile.ZipFile(self.path)
            self.index = {
                item.filename.replace('\\', '/').strip('/'): item
                for item in self.archive.infolist() if not item.is_dir()
            }
        elif self.path.is_dir():
            root = self.path
            if root.name == 'outputs' and (root / 'color_classification').is_dir():
                root = root.parent
            if not (root / CLASS_BASE).is_dir() or not (root / RF_BASE).is_dir():
                raise FileNotFoundError(
                    f'Both {CLASS_BASE} and {RF_BASE} are required beneath: {root}'
                )
            self.path = root
            # Only index outputs, not source archives, virtualenv, or scraped C++ files.
            for base in (CLASS_BASE, RF_BASE):
                for file in (root / base).rglob('*'):
                    if file.is_file():
                        self.index[file.relative_to(root).as_posix()] = file
        else:
            raise FileNotFoundError(f'--source must be a ZIP or project folder: {path}')

    def exists(self, name: str) -> bool:
        return name in self.index

    def text(self, name: str) -> str:
        item = self.index.get(name)
        if item is None:
            raise FileNotFoundError(f'Missing result: {name}')
        if self.archive is not None:
            return self.archive.read(item).decode('utf-8-sig')
        return item.read_text(encoding='utf-8-sig')

    def json(self, name: str) -> dict:
        return json.loads(self.text(name))

    def csv(self, name: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self.text(name))))

    def run_names(self, base: str) -> list[str]:
        prefix = base + '/'
        return sorted({
            k[len(prefix):].split('/')[0]
            for k in self.index if k.startswith(prefix) and k.endswith('/run_info.json')
            and '/' in k[len(prefix):]
        })

    def close(self):
        if self.archive is not None:
            self.archive.close()


def select_runs(src: DataSource, color_run: str | None, rf_run: str | None):
    cands = []
    for name in src.run_names(CLASS_BASE):
        if color_run and name != color_run:
            continue
        base = f'{CLASS_BASE}/{name}'
        info = src.json(base + '/run_info.json')
        counts = info.get('sample_counts') or {}
        if counts.get('train') != EXPECTED_TRAIN or counts.get('test') != EXPECTED_TEST:
            continue
        needed = ('bert', 'codebert', 'tfidf_logreg')
        if not all(src.exists(f'{base}/{m}/predictions.csv') and src.exists(f'{base}/{m}/metrics.json') for m in needed):
            continue
        cands.append((name, base, info))
    if not cands:
        raise ValueError('No 20k C++ classification run containing BERT, CodeBERT and TF-IDF Logistic Regression was found. Use --classification-run to select a run.')
    crun, cbase, cinfo = cands[-1]
    dataset_id = cinfo.get('dataset_id')
    if not dataset_id:
        raise ValueError('Classification run_info.json has no dataset_id')

    rcands = []
    for name in src.run_names(RF_BASE):
        if rf_run and name != rf_run:
            continue
        base = f'{RF_BASE}/{name}'
        info = src.json(base + '/run_info.json')
        ref = info.get('reference') or {}
        counts = ref.get('sample_counts') or {}
        if (ref.get('dataset_id') == dataset_id
                and counts.get('train') == EXPECTED_TRAIN
                and counts.get('test') == EXPECTED_TEST
                and info.get('language') == 'C++'
                and info.get('input') == 'raw code'
                and src.exists(base + '/test/random_forest/predictions.csv')
                and src.exists(base + '/test/random_forest/metrics.json')):
            rcands.append((name, base, info))
    if not rcands:
        raise ValueError('No matching raw-code Random Forest classification run with the SAME dataset_id was found. Mixing different splits is prohibited.')
    rrun, rbase, rinfo = rcands[-1]
    return crun, cbase, cinfo, rrun, rbase, rinfo


def parse_predictions(rows: list[dict], model: str):
    if not rows:
        raise ValueError(f'{model}: predictions.csv is empty')
    raw_rf = model == 'random_forest'
    true_key = 'actual_color' if raw_rf else 'true_color_id'
    pred_key = 'predicted_color' if raw_rf else 'pred_color_id'
    required = ('sample_id', true_key, pred_key)
    if not all(k in rows[0] for k in required):
        raise ValueError(f'{model}: missing columns {required}')
    if any(not r['sample_id'] for r in rows):
        raise ValueError(f'{model}: some sample IDs are empty')
    ids = [r['sample_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{model}: duplicate sample IDs')
    a = np.array([int(r[true_key]) for r in rows], dtype=np.int64)
    p = np.array([int(r[pred_key]) for r in rows], dtype=np.int64)
    if len(a) != EXPECTED_TEST or np.any(a < 0) or np.any(a > 7) or np.any(p < 0) or np.any(p > 7):
        raise ValueError(f'{model}: expected exactly {EXPECTED_TEST} entries with labels 0..7')
    true_name_key = 'actual_color_name' if raw_rf else 'true_color'
    pred_name_key = 'predicted_color_name' if raw_rf else 'pred_color'
    for row, yt, yp in zip(rows, a, p):
        if true_name_key in row and row[true_name_key] != COLORS[int(yt)]:
            raise ValueError(f'{model}: true color name / ID mismatch')
        if pred_name_key in row and row[pred_name_key] != COLORS[int(yp)]:
            raise ValueError(f'{model}: predicted color name / ID mismatch')
        if 'language' in row and not row['language'].lower().startswith('c++'):
            raise ValueError(f'{model}: non-C++ submission found')
    return ids, a, p


def calc_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = np.zeros((8, 8), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    pred_total = cm.sum(axis=0)
    precision = np.divide(tp, pred_total, out=np.zeros(8), where=pred_total != 0)
    recall = np.divide(tp, support, out=np.zeros(8), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(8), where=(precision + recall) != 0)
    # Micro-F1 aggregates TP/FP/FN across the 8 mutually exclusive classes.
    # In single-label multiclass classification it equals Accuracy exactly.
    total_tp = float(tp.sum())
    total_fp = float((pred_total - tp).sum())
    total_fn = float((support - tp).sum())
    micro_f1 = (2.0 * total_tp / (2.0 * total_tp + total_fp + total_fn)
                if (2.0 * total_tp + total_fp + total_fn) > 0.0 else 0.0)
    delta = np.abs(y - pred)
    return dict(
        confusion=cm,
        precision=precision,
        recall=recall,
        f1=f1,
        support=support,
        pred_total=pred_total,
        accuracy=float(np.mean(y == pred)),
        macro_f1=float(np.mean(f1)),
        micro_f1=float(micro_f1),
        weighted_f1=float(np.average(f1, weights=support)),
        within_one_color=float(np.mean(delta <= 1)),
        color_mae=float(np.mean(delta)),
        distance_counts=np.bincount(delta, minlength=8),
    )


def get_models(src: DataSource, cbase: str, rbase: str, dataset_id: str):
    models = {}
    reference_ids, reference_truth = None, None
    for key, display, shade in MODEL_SPECS:
        if key == 'random_forest':
            base = f'{rbase}/test/random_forest'
            detail = 'Raw code / TF-IDF + SVD (64) / Random Forest'
        else:
            base = f'{cbase}/{key}'
            detail = {
                'bert': 'Raw code / BERT / max 256 tokens',
                'codebert': 'Raw code / CodeBERT / max 256 tokens',
                'tfidf_logreg': 'Raw code / TF-IDF + SVD (64) / Logistic Regression',
            }[key]
        rows = src.csv(base + '/predictions.csv')
        saved = src.json(base + '/metrics.json')
        if saved.get('dataset_id', dataset_id) != dataset_id:
            raise ValueError(f'{display}: conflicting dataset_id in metrics.json')
        ids, y, pred = parse_predictions(rows, key)
        if reference_ids is None:
            reference_ids, reference_truth = ids, y
        elif ids != reference_ids or not np.array_equal(y, reference_truth):
            raise ValueError(f'{display}: Test sample IDs/order/true labels differ. Refusing to compare mismatched data.')
        stats = calc_metrics(y, pred)
        expected_f1 = saved.get('macro_f1_all8') if saved.get('macro_f1_all8') is not None else saved.get('macro_f1')
        if (not np.isclose(stats['accuracy'], float(saved['accuracy']), atol=1e-9)
                or not np.isclose(stats['macro_f1'], float(expected_f1), atol=1e-9)):
            raise ValueError(f'{display}: saved metrics disagree with predictions.csv')
        models[key] = dict(name=display, shade=shade, detail=detail, rows=rows,
                           ids=ids, actual=y, predicted=pred, stats=stats, source_path=base)
    return models


def configure_plot():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def save_figure(fig, path: Path, dpi: int):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  {path.name}')


def plot_overall(models: dict, out: Path, dpi: int):
    """Three side-by-side summary bars for Accuracy, Macro-F1 and Micro-F1."""
    names = [models[k]['name'] for k, _, _ in MODEL_SPECS]
    vals = [models[k]['stats'] for k, _, _ in MODEL_SPECS]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12.0, 6.2))
    w = .24
    fields = (
        (-w, 'accuracy', 'Accuracy', '#367ab5'),
        (0, 'macro_f1', 'Macro-F1 (8 classes)', '#e49a46'),
        (w, 'micro_f1', 'Micro-F1', '#19a2a1'),
    )
    for dx, field, label, shade in fields:
        bars = ax.bar(x + dx, [v[field]*100 for v in vals], w,
                      label=label, color=shade)
        for b in bars:
            ax.annotate(f'{b.get_height():.3f}%',
                        (b.get_x()+b.get_width()/2, b.get_height()),
                        ha='center', xytext=(0, 4), textcoords='offset points',
                        fontsize=8.4)
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(v['accuracy']*100 for v in vals)*1.38)
    ax.set_ylabel('Test score (%)')
    ax.set_title('C++ raw code / 20,000 train / 8-color classification\n'
                 'Accuracy, Macro-F1 and Micro-F1 (Test n=800)')
    ax.legend(loc='upper left', ncol=3)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.text(.5, .02, 'Single-label multiclass classification: Micro-F1 = Accuracy',
             ha='center', va='bottom', fontsize=9, color='#465363')
    fig.subplots_adjust(bottom=.14)
    save_figure(fig, out, dpi)


def plot_single_score(models: dict, field: str, out: Path, dpi: int):
    """One bar chart per requested overall metric, with consistent vertical scale."""
    if field not in ('accuracy', 'macro_f1', 'micro_f1'):
        raise ValueError('Unknown overall metric: '+field)
    label = {'accuracy': 'Accuracy', 'macro_f1':'Macro-F1 (8 classes)',
             'micro_f1':'Micro-F1'}[field]
    x = np.arange(len(MODEL_SPECS))
    vals = [100*models[key]['stats'][field] for key, _, _ in MODEL_SPECS]
    fig, ax = plt.subplots(figsize=(10.4, 5.7))
    bars = ax.bar(x, vals, color=[shade for _, _, shade in MODEL_SPECS],
                  width=.62)
    for b in bars:
        ax.annotate(f'{b.get_height():.3f}%',
                    (b.get_x()+b.get_width()/2,b.get_height()),
                    ha='center',xytext=(0,5),textcoords='offset points',fontsize=11)
    ax.set_xticks(x,[label for _,label,_ in MODEL_SPECS])
    global_max=max(100*models[key]['stats'][metric] for key, _, _ in MODEL_SPECS
                   for metric in ('accuracy', 'macro_f1', 'micro_f1'))
    ax.set_ylim(0,max(35.0,global_max*1.23))  # consistent across 3 plots
    ax.set_ylabel(f'Test {label} (%)')
    ax.set_title(f'C++ raw code / 20,000 train / 8-color classification\n'
                 f'Test {label} (n=800)')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    if field=='micro_f1':
        fig.text(.5,.02,'For single-label multiclass classification, Micro-F1 = Accuracy',
                 ha='center',fontsize=9,color='#465363')
        fig.subplots_adjust(bottom=.16)
    save_figure(fig,out,dpi)

def plot_per_color(models: dict, field: str, out: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    x = np.arange(8)
    w = .19
    for j, (key, label, shade) in enumerate(MODEL_SPECS):
        vals = models[key]['stats'][field]
        ax.bar(x + (j-1.5)*w, vals, w, label=label, color=shade)
    supports = models['bert']['stats']['support']
    ax.set_xticks(x, [f'{c}\n(n={n})' for c,n in zip(COLORS,supports)])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(field.capitalize() + ' (higher is better)')
    ax.set_title(f'C++ raw code / 20,000 train / Test\nPer-color {field.upper()}: four-model comparison')
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.0))
    ax.grid(axis='y', alpha=.17)
    ax.set_axisbelow(True)
    save_figure(fig, out, dpi)


def plot_confusion(models: dict, out: Path, dpi: int, normalized: bool):
    fig, axes = plt.subplots(2, 2, figsize=(14.7, 12.4), constrained_layout=True)
    vals_all = []
    for key, _, _ in MODEL_SPECS:
        cm = models[key]['stats']['confusion']
        if normalized:
            sums = cm.sum(axis=1, keepdims=True)
            vals = 100 * np.divide(cm, sums, out=np.zeros((8,8),dtype=float), where=sums!=0)
        else:
            vals = cm
        vals_all.append(vals)
    vmax = 100 if normalized else max(int(x.max()) for x in vals_all)
    for ax, (key, name, _), vals in zip(axes.flat, MODEL_SPECS, vals_all):
        im = ax.imshow(vals, cmap='Blues', vmin=0, vmax=vmax, aspect='equal')
        for i in range(8):
            for j in range(8):
                val = float(vals[i,j])
                ax.text(j, i, f'{val:.1f}' if normalized else str(int(val)),
                        color='white' if val >= vmax*0.53 else '#1f2937',
                        fontsize=7.6, ha='center', va='center')
        ax.set_title(name, fontsize=13, weight='semibold')
        ax.set_xticks(range(8), COLORS, rotation=45, ha='right')
        ax.set_yticks(range(8), COLORS)
        ax.set_xlabel('Predicted color')
        ax.set_ylabel('Actual color')
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.76,
                 label='Row percentage (%)' if normalized else 'Number of samples')
    fig.suptitle('C++ / 20,000 train / Test (n=800)\n' +
                 ('Confusion matrices, normalized by actual color (%)' if normalized else 'Confusion matrices, counts'), fontsize=15)
    save_figure(fig, out, dpi)



def plot_individual_confusion(model: dict, out: Path, dpi: int, normalized: bool):
    """Write an individual labeled 8x8 confusion matrix for one model."""
    cm = model['stats']['confusion']
    if normalized:
        sums = cm.sum(axis=1, keepdims=True)
        vals = 100*np.divide(cm, sums, out=np.zeros((8,8), dtype=float), where=sums != 0)
        vmax = 100
    else:
        vals = cm
        vmax = max(1,int(cm.max()))
    fig,ax=plt.subplots(figsize=(9.8,8.5))
    im=ax.imshow(vals,cmap='Blues',vmin=0,vmax=vmax,aspect='equal')
    for i in range(8):
        for j in range(8):
            value=float(vals[i,j])
            ax.text(j,i,f'{value:.1f}%' if normalized else str(int(value)),
                    color='white' if value>=vmax*.52 else '#1f2937',
                    fontsize=10,ha='center',va='center')
    ax.set_xticks(range(8),COLORS,rotation=45,ha='right')
    ax.set_yticks(range(8),[f'{c} (n={n})' for c,n in zip(COLORS,cm.sum(axis=1))])
    ax.set_xlabel('Predicted color')
    ax.set_ylabel('Actual color')
    ax.set_title(f"{model['name']} — C++ raw code / Train 20,000 / Test 800\n"+
                 ('Row-normalized confusion matrix (%)' if normalized
                  else 'Confusion matrix (sample counts)'),pad=14)
    fig.colorbar(im,ax=ax,shrink=.8,label='Row percentage (%)' if normalized
                 else 'Number of Test samples')
    fig.tight_layout()
    save_figure(fig,out,dpi)


def write_individual_confusion_csv(model: dict, out: Path, normalized: bool):
    cm = model['stats']['confusion']
    if normalized:
        sums=cm.sum(axis=1,keepdims=True)
        values=100*np.divide(cm,sums,out=np.zeros((8,8),dtype=float),where=sums!=0)
        values=values.round(5)
    else:
        values=cm
    write_csv(out,['Actual / Predicted',*COLORS],
              [[name,*[float(v) if normalized else int(v) for v in row]]
               for name,row in zip(COLORS,values)])

def plot_prediction_distribution(models: dict, out: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(13.2, 6.0))
    x = np.arange(8)
    w = .17
    y = models['bert']['stats']['support']
    ax.bar(x-2*w, y, w, color='#a7b1bc', label='Actual')
    for j, (key, label, shade) in enumerate(MODEL_SPECS):
        ax.bar(x+(j-1)*w, models[key]['stats']['pred_total'], w, label=label, color=shade)
    ax.set_xticks(x, COLORS)
    ax.set_ylabel('Number of Test samples')
    ax.set_title('Actual vs predicted color counts (C++ / Test n=800)')
    ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.05))
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    save_figure(fig, out, dpi)


def plot_distance(models: dict, out: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(11.4, 5.9))
    x = np.arange(8)
    w = .2
    for j, (key, label, shade) in enumerate(MODEL_SPECS):
        vals = models[key]['stats']['distance_counts'] * 100 / EXPECTED_TEST
        ax.bar(x + (j-1.5)*w, vals, w, label=label, color=shade)
    ax.set_xticks(x)
    ax.set_xlabel('Absolute color-rank error  |actual - predicted|')
    ax.set_ylabel('Percentage of Test samples (%)')
    ax.set_title('How many color ranks do the four models miss by? (Test n=800)')
    ax.legend(ncol=4)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    save_figure(fig, out, dpi)


def plot_splits(src: DataSource, cbase: str, models: dict, out: Path, dpi: int):
    rows = src.csv(cbase + '/label_distribution.csv')
    data = {r.get('color', r.get('Color')): r for r in rows}
    x = np.arange(8)
    fig, ax = plt.subplots(figsize=(12, 5.7))
    w = .25
    for dx, split, shade in [(-1,'train','#3978b7'),(0,'valid','#15a187'),(1,'test','#d78a31')]:
        counts = np.array([int(data[c][split]) for c in COLORS])
        if split=='test' and not np.array_equal(counts, models['bert']['stats']['support']):
            raise ValueError('Test label distribution does not match predictions')
        if split=='train' and int(counts.sum()) != EXPECTED_TRAIN:
            raise ValueError('Train is not 20,000 samples')
        ax.bar(x + dx*w, counts/counts.sum()*100, w, label=f'{split.capitalize()} (n={sum(counts):,})', color=shade)
    ax.set_xticks(x, COLORS)
    ax.set_ylabel('Share in each split (%)')
    ax.set_title('Class distribution by split (identical for all four models)')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    save_figure(fig,out,dpi)


def write_csv(path: Path, headers: list[str], lines: list[list[Any]]):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(lines)


def generate(src: DataSource, out: Path, dpi: int, color_run: str | None, rf_run: str | None):
    crun, cbase, cinfo, rrun, rbase, rinfo = select_runs(src,color_run,rf_run)
    if cinfo['sample_counts']['valid'] != 800 or rinfo['reference']['sample_counts']['valid'] != 800:
        raise ValueError('Validation split must have exactly 800 samples')
    dataset_id = cinfo['dataset_id']
    models = get_models(src, cbase, rbase, dataset_id)
    out.mkdir(parents=True, exist_ok=True)
    configure_plot()
    plot_overall(models, out/'01_accuracy_macro_micro_f1.png', dpi)
    plot_per_color(models, 'f1', out/'02_per_color_f1.png', dpi)
    plot_confusion(models, out/'03_confusion_matrices_counts.png', dpi, normalized=False)
    plot_confusion(models, out/'04_confusion_matrices_percent.png', dpi, normalized=True)
    plot_prediction_distribution(models, out/'05_actual_vs_predicted_counts.png', dpi)
    plot_per_color(models, 'recall', out/'06_per_color_recall.png', dpi)
    plot_distance(models, out/'07_color_rank_error.png', dpi)
    plot_splits(src, cbase, models, out/'08_split_distribution.png', dpi)
    plot_single_score(models, 'accuracy', out/'09_accuracy_only.png', dpi)
    plot_single_score(models, 'macro_f1', out/'10_macro_f1_only.png', dpi)
    plot_single_score(models, 'micro_f1', out/'11_micro_f1_only.png', dpi)

    individual = out/'confusion_matrices'
    individual.mkdir(exist_ok=True)
    for key, _, _ in MODEL_SPECS:
        model=models[key]
        plot_individual_confusion(model,individual/f'{key}_counts.png',dpi,False)
        plot_individual_confusion(model,individual/f'{key}_row_percent.png',dpi,True)
        write_individual_confusion_csv(model,individual/f'{key}_counts.csv',False)
        write_individual_confusion_csv(model,individual/f'{key}_row_percent.csv',True)

    summary, by_color = [], []
    for key, name, _ in MODEL_SPECS:
        d = models[key]
        m = d['stats']
        summary.append([name, key, EXPECTED_TRAIN, 800, EXPECTED_TEST, dataset_id,
                        m['accuracy'], m['macro_f1'], m['micro_f1'], m['weighted_f1'],
                        m['within_one_color'], m['color_mae'], d['detail']])
        for j,c in enumerate(COLORS):
            by_color.append([name, c, j, int(m['support'][j]), int(m['pred_total'][j]),
                             float(m['precision'][j]), float(m['recall'][j]), float(m['f1'][j])])
    write_csv(out/'metrics_summary.csv',
              ['model','model_key','train','valid','test','dataset_id','accuracy','macro_f1_all8',
               'micro_f1','weighted_f1','within_one_color','color_mae','input_features'],summary)
    write_csv(out/'per_color_metrics.csv',
              ['model','color','color_id','support','predicted_count','precision','recall','f1'],by_color)

    order = [m[0] for m in MODEL_SPECS]
    ref = models[order[0]]
    rows = []
    for i in range(EXPECTED_TEST):
        rows.append([ref['ids'][i], int(ref['actual'][i]), COLORS[int(ref['actual'][i])],
                     *[int(models[key]['predicted'][i]) for key in order]])
    write_csv(out/'aligned_test_predictions.csv',
              ['sample_id','true_color_id','true_color',*['pred_'+key for key in order]],rows)
    source_info = {
        'task':'supervised 8-color classification (not regression)',
        'language':'C++', 'input':'raw source code',
        'train':20000,'valid':800,'test':800,'dataset_id':dataset_id,
        'source':str(src.path),
        'classification_run':crun,
        'raw_random_forest_run':rrun,
        'models':{key:models[key]['source_path'] for key in order},
        'validation':'same dataset ID, same ordered 800 Test sample IDs and true colors, metrics recomputed from predictions',
        'note':'All charts derived from saved results. No training or claim of statistical significance. For single-label multiclass, Micro-F1 equals Accuracy.',
    }
    (out/'SOURCE_INFO.json').write_text(json.dumps(source_info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nCompleted. Summary:')
    for row in summary:
        print(f'  {row[0]:22s} Accuracy={row[6]*100:.3f}%  Macro-F1={row[7]:.4f}  Micro-F1={row[8]:.4f}')
    print(f'Output: {out}\n19 PNGs + 11 CSVs + SOURCE_INFO.json')


def auto_source() -> Path:
    for root in (Path.cwd(),Path(__file__).resolve().parent):
        if (root/CLASS_BASE).is_dir() and (root/RF_BASE).is_dir():
            return root
        files = sorted(root.glob('analysis_results*.zip'),key=lambda x:x.stat().st_mtime,reverse=True)
        if files:
            return files[0]
    raise FileNotFoundError('No results found; specify --source analysis_results.zip or --source skill_pipeline folder')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path,help='Results ZIP or skill_pipeline root directory')
    parser.add_argument('--classification-run',help='Optional explicit outputs/color_classification run timestamp')
    parser.add_argument('--rf-run',help='Optional explicit outputs/color_raw_rf_cpp20000 run timestamp')
    parser.add_argument('--out', type=Path,help='Output folder (default plots_cpp20000_8color_four_models)')
    parser.add_argument('--dpi', type=int,default=180)
    args=parser.parse_args(argv)
    if not 60 <= args.dpi <= 600:
        parser.error('--dpi must be 60..600')
    src=DataSource(args.source or auto_source())
    try:
        generate(src,args.out or (Path.cwd()/'figures'/'plots_cpp20000_8color_four_models'),
                 args.dpi,args.classification_run,args.rf_run)
    finally:
        src.close()
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, zipfile.BadZipFile) as ex:
        print(f'ERROR: {ex}',file=sys.stderr)
        sys.exit(1)
