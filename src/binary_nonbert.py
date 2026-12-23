"""C++ Gray-vs-nonGray: TF-IDF / AST, supervised classifiers and k=2 K-means.

Works with immutable n6000/n12000/n20000 C++ selections from src.cluster_sizes.
No BERT download, no regression, no re-splitting, no manifest regeneration.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
                             average_precision_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score,
                             silhouette_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import yaml

SIZES = (6000, 12000, 20000)
SPLITS = ('train', 'valid', 'test')
FEATURES = ('raw_tfidf', 'ast_nodes_tfidf', 'ast_stats')
METHODS = ('logistic', 'random_forest', 'mlp', 'kmeans')
LABELS = ('Non-gray (>=400)', 'Gray (<400)')


def rating_labels(rows):
    ratings = np.asarray([row['rating'] for row in rows], dtype=float)
    if np.any(~np.isfinite(ratings)) or np.any(ratings < 0):
        raise ValueError('Invalid Rating in selected samples')
    return (ratings < 400).astype(int)


def metrics(y, predictions, probabilities=None):
    """Gray (id=1) is the positive class; always use 2-class macro F1."""
    y, p = np.asarray(y), np.asarray(predictions)
    prec, rec, f1, supports = precision_recall_fscore_support(
        y, p, labels=[0, 1], zero_division=0)
    m = {'samples': int(len(y)), 'accuracy': float(accuracy_score(y, p)),
         'macro_f1': float(f1.mean()), 'gray_f1': float(f1[1]),
         'gray_precision': float(prec[1]), 'gray_recall': float(rec[1]),
         'gray_support': int(supports[1]), 'nongray_support': int(supports[0]),
         'balanced_accuracy': (float(balanced_accuracy_score(y, p))
                               if len(np.unique(y)) == 2 else None),
         'roc_auc': None, 'pr_auc_gray': None}
    if probabilities is not None and len(np.unique(y)) == 2:
        m['roc_auc'] = float(roc_auc_score(y, probabilities))
        m['pr_auc_gray'] = float(average_precision_score(y, probabilities))
    return m


def plot_confusion(destination, y, predicted):
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    counts = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm * 100, counts, out=np.zeros((2, 2), dtype=float), where=counts > 0)
    for name, data in [('confusion_matrix.csv', cm), ('confusion_matrix_percent.csv', pct)]:
        pd.DataFrame(data, index=LABELS, columns=LABELS).to_csv(destination / name,
                                                                 encoding='utf-8-sig', index_label='Actual')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for ax, data, title, maximum, perc in (
            (axes[0], cm, 'Counts', max(cm.max(), 1), False),
            (axes[1], pct, 'Row-normalized (%)', 100, True)):
        im = ax.imshow(data, cmap='Blues', vmin=0, vmax=maximum)
        ax.set(xticks=[0, 1], yticks=[0, 1], title=title,
               xlabel='Predicted label', ylabel='Actual label')
        ax.set_xticklabels(LABELS, rotation=15)
        ax.set_yticklabels(LABELS)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{data[i,j]:.1f}%' if perc else str(int(data[i,j])),
                        ha='center', va='center',
                        color='white' if data[i,j] > maximum * .52 else 'black')
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.savefig(destination / 'confusion_matrix.png', dpi=155)
    plt.close(fig)


def parser_for_cpp():
    """Use the already installed parser adapter from the prior binary patch."""
    try:
        from src.models.binary_rating.ast_sequence import cpp_parser
        return cpp_parser()[0]
    except (ImportError, ModuleNotFoundError):
        try:
            from tree_sitter import Language, Parser
            import tree_sitter_cpp
            lang = Language(tree_sitter_cpp.language())
            try:
                return Parser(lang)
            except TypeError:
                parser = Parser()
                parser.language = lang
                return parser
        except (ImportError, AttributeError, TypeError) as e:
            raise RuntimeError('C++ AST parser required: pip install tree-sitter tree-sitter-cpp') from e


def ast_representations(source, parser, max_nodes=10000):
    """Single C++ parse yields node sequence and statistical features."""
    root = parser.parse(source.encode('utf-8', errors='replace')).root_node
    if root is None:
        raise ValueError('C++ parser produced no root')
    stack = [(root, 0)]
    names, depth_sum, max_depth, leaf_nodes = [], 0, 0, 0
    while stack and len(names) < max_nodes:
        node, depth = stack.pop()
        if not node.is_named:
            continue
        names.append(node.type)
        depth_sum += depth
        max_depth = max(depth, max_depth)
        children = node.named_children
        leaf_nodes += int(not children)
        stack.extend((child, depth + 1) for child in reversed(children))
    if not names:
        raise ValueError('No C++ AST named nodes')
    feature = {f'node:{name}': float(count) for name, count in Counter(names).items()}
    feature.update({'total_named_nodes': len(names), 'mean_depth': depth_sum / len(names),
                    'max_depth': max_depth, 'leaf_fraction': leaf_nodes / len(names),
                    'parse_has_error': int(root.has_error), 'node_limit_hit': int(bool(stack))})
    return ' '.join(names), feature


def load_samples(config, run_dirs):
    """Use immutable study sample selections; same held-out IDs and label values."""
    from src.cluster_sizes import load_reference, check_paired
    from src.cluster import code_dir, fetch_records

    project = config['_project']
    max_length = int(config['max_length'])
    refs = {n: load_reference(project, n, max_length, run_dirs.get(n)) for n in SIZES}
    nested = check_paired(refs, require_val_test=int(config['expected_heldout']))
    unique_manifests = {hashlib.sha256(refs[n]['manifest'].read_bytes()).hexdigest() for n in SIZES}
    if len(unique_manifests) != 1:
        raise ValueError('Selections must reference the same manifest for safe reuse')
    selected = {split: [] for split in SPLITS}
    seen = set()
    # Use union to support nonnested selections too; still warn if train is not nested.
    for n in reversed(SIZES):
        for split in SPLITS:
            for sid in refs[n]['ids'][split]:
                if sid not in seen:
                    selected[split].append(sid)
                    seen.add(sid)
    data_root = code_dir(project, config, config.get('_data_dir'))
    union = fetch_records(refs[SIZES[0]]['manifest'], selected, data_root)
    lookup = {r['sample_id']: r for split in SPLITS for r in union[split]}
    if len(lookup) != len(seen):
        raise ValueError('Could not resolve all selected samples')
    for row in lookup.values():
        if 'c++' not in str(row['language']).lower():
            raise ValueError(f'Not C++: {row["sample_id"]}: {row["language"]}')
    groups = {n: {split: [lookup[sid] for sid in refs[n]['ids'][split]]
                  for split in SPLITS} for n in SIZES}
    anchor = {split: {r['sample_id']: r['rating'] for r in groups[SIZES[0]][split]}
              for split in ('valid', 'test')}
    for n in SIZES[1:]:
        for split in ('valid', 'test'):
            if any(row['rating'] != anchor[split][row['sample_id']] for row in groups[n][split]):
                raise ValueError('Held-out Rating differs across datasets')
    info = {'sizes': list(SIZES), 'nested_train': nested, 'data_root': str(data_root),
            'manifest_sha256': next(iter(unique_manifests)),
            'references': {str(n): {'dataset_id': refs[n].get('dataset_id'),
                                    'run_dir': refs[n]['run_dir'],
                                    'ids_sha256': {s: hashlib.sha256('\n'.join(sorted(refs[n]['ids'][s])).encode()).hexdigest()
                                                   for s in SPLITS}} for n in SIZES}}
    return groups, union, info


def read_representations(union, representations, ast_max_nodes):
    """Do not write one file per submission; build text/AST once in memory."""
    all_rows = [r for split in SPLITS for r in union[split]]
    parser = parser_for_cpp() if any(s.startswith('ast_') for s in representations) else None
    data = {r: {} for r in representations}
    problems = 0
    for index, row in enumerate(all_rows, 1):
        sid = row['sample_id']
        source = row['path'].read_text(encoding='utf-8', errors='replace')
        if 'raw_tfidf' in data:
            data['raw_tfidf'][sid] = source
        if parser:
            nodes, statistics = ast_representations(source, parser, ast_max_nodes)
            if 'ast_nodes_tfidf' in data:
                data['ast_nodes_tfidf'][sid] = nodes
            if 'ast_stats' in data:
                data['ast_stats'][sid] = statistics
            problems += statistics['parse_has_error']
        if index % 5000 == 0:
            print(f'  Processed {index}/{len(all_rows)} C++ files', flush=True)
    if parser:
        print(f'AST parse_has_error samples: {problems}/{len(all_rows)}', flush=True)
    return data


def feature_matrix(representation, rows, features, config):
    """Fit TF-IDF/DictVectorizer *only on Train*; transform Test/Valid."""
    documents = {split: [features[r['sample_id']] for r in rows[split]] for split in SPLITS}
    if representation == 'ast_stats':
        extractor = make_pipeline(DictVectorizer(sparse=True), StandardScaler(with_mean=False))
    else:
        settings = config.get('tfidf', {})
        extractor = TfidfVectorizer(
            token_pattern=r'(?u)\b\w+\b', lowercase=False,
            ngram_range=(1, 2), max_features=int(settings.get('max_features', 12000)),
            min_df=int(settings.get('min_df', 2)), sublinear_tf=True,
            dtype=np.float32)
    x_train = extractor.fit_transform(documents['train'])
    return extractor, {'train': x_train,
                       'valid': extractor.transform(documents['valid']),
                       'test': extractor.transform(documents['test'])}


def cluster_alignment(train_actual, train_clusters):
    """Assign 2 cluster IDs to two labels using Train labels *after* KMeans fit."""
    matrix = confusion_matrix(train_actual, train_clusters, labels=[0, 1])
    truth, cluster_id = linear_sum_assignment(-matrix)
    return {int(c): int(label) for label, c in zip(truth, cluster_id)}, matrix


def learner(name, config, seed, train_len):
    if name == 'logistic':
        return LogisticRegression(max_iter=int(config.get('logistic_max_iter', 1200)),
                                  class_weight='balanced', random_state=seed)
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=int(config.get('trees', 150)),
                                      min_samples_leaf=2, class_weight='balanced_subsample',
                                      n_jobs=-1, random_state=seed)
    if name == 'mlp':
        epochs = int(config.get('mlp_epochs', 25))
        return MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=min(128, train_len),
                             max_iter=epochs, early_stopping=False,
                             n_iter_no_change=epochs + 1, random_state=seed)
    if name == 'kmeans':
        return MiniBatchKMeans(n_clusters=2, n_init=5, batch_size=512,
                               random_state=seed)
    raise ValueError(name)


def execute_model(name, x, y, settings, seed):
    clf = learner(name, settings, seed, len(y['train']))
    if name == 'kmeans':
        clf.fit(x['train'])  # NO Rating label passed to fit()!
        train_clusters = clf.predict(x['train']).astype(int)
        mapping, train_contingency = cluster_alignment(y['train'], train_clusters)
        test_clusters = clf.predict(x['test']).astype(int)
        predictions = np.array([mapping[c] for c in test_clusters], dtype=int)
        extra = {'train_cluster_label_counts': train_contingency.tolist(),
                 'cluster_to_rating_label': mapping,
                 'test_ari': float(adjusted_rand_score(y['test'], test_clusters)),
                 'test_ami': float(adjusted_mutual_info_score(y['test'], test_clusters))}
        if len(np.unique(train_clusters)) > 1:
            try:
                extra['train_silhouette'] = float(silhouette_score(
                    x['train'], train_clusters, sample_size=min(len(train_clusters), 400),
                    random_state=seed))
            except ValueError:
                extra['train_silhouette'] = None
        return clf, predictions, None, test_clusters, extra
    clf.fit(x['train'], y['train'])
    predictions = clf.predict(x['test']).astype(int)
    probs = clf.predict_proba(x['test'])[:, list(clf.classes_).index(1)]
    return clf, predictions, probs, None, {}


def save_output(folder, rows, y, prediction, probabilities, clusters, stats, name):
    plot_confusion(folder, y, prediction)
    pd.DataFrame([{
        'sample_id': row['sample_id'], 'user_id': row['user_id'],
        'rating': float(row['rating']), 'true_gray': int(t), 'pred_gray': int(p),
        'prob_gray': (float(probabilities[i]) if probabilities is not None else None),
        'cluster_id': (int(clusters[i]) if clusters is not None else None),
    } for i, (row, t, p) in enumerate(zip(rows, y, prediction))]).to_csv(
        folder / 'predictions.csv', index=False, encoding='utf-8-sig')
    (folder / 'metrics.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')


def compare_charts(table, root):
    for metric in ('macro_f1', 'gray_f1', 'balanced_accuracy', 'test_ari', 'test_ami'):
        if metric not in table:
            continue
        fig, ax = plt.subplots(figsize=(10, 5.7), layout='constrained')
        for (representation, method), group in table.groupby(['representation', 'method']):
            if metric.startswith('test_') and method != 'kmeans':
                continue
            ordered = group.sort_values('train_size')
            if ordered[metric].notna().any():
                ax.plot(ordered['train_size'], ordered[metric], marker='o',
                        label=f'{representation} / {method}')
        ax.set(xlabel='Train submissions', ylabel=metric,
               title=f'C++ Gray (<400) binary experiment: {metric}')
        ax.set_xticks(list(SIZES))
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, ncol=2)
        fig.savefig(root / f'comparison_{metric}.png', dpi=160)
        plt.close(fig)


def run(config_path='configs/binary_nonbert.yaml', *, representations=FEATURES,
        methods=('logistic', 'random_forest', 'kmeans'), sizes=None,
        run_dirs=None, data_dir=None, output_dir=None, check_only=False):
    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8-sig')) or {}
    cfg['_project'] = config_path.parent.parent
    cfg['_data_dir'] = data_dir
    if sizes is None:
        sizes = SIZES
    if set(representations) - set(FEATURES) or not representations:
        raise ValueError('Unknown feature representation')
    if set(methods) - set(METHODS) or not methods:
        raise ValueError('Unknown classifier/clusterer')
    if set(sizes) - set(SIZES) or not sizes:
        raise ValueError('Sizes must be 6000, 12000, 20000')
    # For paired study we validate all three fixed references, even if fitting subset.
    groups, union, reference_info = load_samples(cfg, run_dirs or {})
    counts = {str(n): {split: {'gray': int(rating_labels(groups[n][split]).sum()),
                           'nongray': len(groups[n][split]) - int(rating_labels(groups[n][split]).sum())}
                  for split in SPLITS} for n in SIZES}
    print('C++ only; binary labels: Gray (<400)=1, non-Gray (>=400)=0')
    for n in SIZES:
        print(f'n={n}: {counts[str(n)]}')
    if check_only:
        print('CHECK ONLY: No model fit and no outputs written')
        return None
    for n in sizes:
        if min(counts[str(n)]['train'].values()) == 0:
            raise ValueError(f'n={n}: Train has only one of two classes')
    out = study_dir(cfg["_project"], "binary_nonbert", output_dir)
    metadata = {'purpose': 'C++ non-BERT binary supervised classification and k=2 clustering',
                'positive': 'Gray (<400)', 'models': list(methods),
                'features': list(representations), 'reference': reference_info,
                'counts': counts, 'settings': {k: v for k, v in cfg.items() if not k.startswith('_')},
                'data_dir': str(cfg['_data_dir'] or cfg.get('data_dir')),
                'seed': int(cfg.get('seed', 42))}
    # Preserve previous settings/IDs when resuming, allow selecting more methods later.
    meta = out / 'run_info.json'
    if output_dir and out.exists() and any(out.iterdir()):
        if not meta.exists():
            raise FileExistsError(f'Output is not empty without run_info.json: {out}')
        old = json.loads(meta.read_text(encoding='utf-8'))
        for key in ('reference', 'counts', 'settings', 'data_dir', 'seed'):
            if old.get(key) != metadata[key]:
                raise ValueError(f'Existing output has different {key}; choose a new --output-dir')
        metadata['models'] = sorted(set(old['models']) | set(methods))
        metadata['features'] = sorted(set(old['features']) | set(representations))
    out.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    known = []
    compare = out / 'comparison.csv'
    if compare.exists():
        known = pd.read_csv(compare).to_dict('records')
    # One majority baseline per train size, independent of feature representation.
    for n in sizes:
        dest = study_path(out, f"n{n}/majority")
        if (dest / 'metrics.json').is_file():
            base = json.loads((dest / 'metrics.json').read_text(encoding='utf-8'))
        else:
            if dest.exists():
                raise FileExistsError(f'Incomplete baseline: {dest}')
            with study_run(out, f"n{n}/majority", groups=groups[n],
                           dataset_id=reference_info["references"][str(n)]["dataset_id"],
                           label=f"study_cpp_n{n}", task="classification_binary", model="majority",
                           representation="none", seed=metadata["seed"], cfg={}) as dest:
                rows = groups[n]
                clf = DummyClassifier(strategy='most_frequent')
                zeros = np.zeros((len(rows['train']), 1), dtype=np.int8)
                clf.fit(zeros, rating_labels(rows['train']))
                predictions = clf.predict(np.zeros((len(rows['test']), 1)))
                base = metrics(rating_labels(rows['test']), predictions)
                base.update({'representation': 'none', 'method': 'majority', 'train_size': n,
                             'dataset_id': reference_info['references'][str(n)]['dataset_id'],
                             'elapsed_seconds': 0.0})
                save_output(dest, rows['test'], rating_labels(rows['test']), predictions,
                            None, None, base, 'majority')
                joblib.dump(clf, dest / 'model.joblib')
        known = [r for r in known if not (r.get('method') == 'majority' and
                 int(r.get('train_size', -1)) == n)]
        known.append(base)
    pd.DataFrame(known).sort_values(['representation', 'method', 'train_size']).to_csv(
        compare, index=False, encoding='utf-8-sig')
    representations_data = read_representations(union, representations, int(cfg.get('ast_max_nodes', 10000)))
    seed = int(cfg.get('seed', 42))
    for feature in representations:
        for n in sizes:
            rows = groups[n]
            subset = {split: rating_labels(rows[split]) for split in SPLITS}
            feature_path = out / f'n{n}' / feature
            feature_path.mkdir(parents=True, exist_ok=True)
            paths = {m: study_path(out, f"n{n}/{feature}/{m}") for m in methods}
            todo = [m for m, path in paths.items() if not (path / "metrics.json").exists()]
            if not todo:
                print(f'REUSE n={n}/{feature}: all requested results already saved')
                continue
            print(f'FEATURES n={n}/{feature}', flush=True)
            encoder, matrices = feature_matrix(feature, rows, representations_data[feature], cfg)
            # Pipeline saved once per (size, representation); avoid per-submission caches.
            joblib.dump(encoder, feature_path / 'feature_pipeline.joblib')
            for method in todo:
                destination = paths[method]
                if destination.exists():
                    raise FileExistsError(f'Incomplete result {destination}; check before rerunning')
                with study_run(out, f"n{n}/{feature}/{method}", groups=rows,
                               dataset_id=reference_info["references"][str(n)]["dataset_id"],
                               label=f"study_cpp_n{n}", task="clustering" if method == "kmeans" else "classification_binary",
                               model=method, representation=feature, seed=seed, cfg=metadata["settings"]) as destination:
                    start = time.monotonic()
                    print(f'  FIT {method}', flush=True)
                    fitted, preds, prob, clusters, extra = execute_model(method, matrices, subset, cfg, seed)
                    result = metrics(subset['test'], preds, prob)
                    if method == 'kmeans':
                        valid_cluster = fitted.predict(matrices['valid']).astype(int)
                        valid_pred = np.array([extra['cluster_to_rating_label'][int(k)]
                                               for k in valid_cluster], dtype=int)
                        valid_prob = None
                    else:
                        valid_pred = fitted.predict(matrices['valid']).astype(int)
                        valid_prob = fitted.predict_proba(matrices['valid'])[:,
                                     list(fitted.classes_).index(1)]
                    valid_metrics = metrics(subset['valid'], valid_pred, valid_prob)
                    result.update({f'valid_{key}': value for key, value in valid_metrics.items()})
                    result.update({'representation': feature, 'method': method, 'train_size': n,
                                   'dataset_id': reference_info['references'][str(n)]['dataset_id'],
                                   'elapsed_seconds': round(time.monotonic() - start, 2), **extra})
                    save_output(destination, rows['test'], subset['test'], preds, prob, clusters,
                                result, method)
                    joblib.dump(fitted, destination / 'model.joblib')
                    if method == 'mlp' and getattr(fitted, 'loss_curve_', None):
                        plt.figure(figsize=(7, 4))
                        plt.plot(range(1, len(fitted.loss_curve_) + 1), fitted.loss_curve_)
                        plt.xlabel('Epoch'); plt.ylabel('Train loss'); plt.title('MLP Training')
                        plt.savefig(destination / 'learning_curves.png', dpi=155)
                        plt.close()
                if not (out / "runs.json").exists():
                    (destination / 'run_info.json').write_text(
                        json.dumps({'feature': feature, 'method': method, 'train_size': n,
                                    'dataset_id': result['dataset_id'], 'seed': seed}, indent=2),
                        encoding='utf-8')
                known = [x for x in known if not (x.get('representation') == feature and
                         x.get('method') == method and int(x.get('train_size', -1)) == n)]
                known.append(result)
                frame = pd.DataFrame(known).sort_values(['representation', 'method', 'train_size'])
                frame.to_csv(compare, index=False, encoding='utf-8-sig')
                compare_charts(frame, out)
                print(f'  DONE {method} n={n}: macro-F1={result["macro_f1"]:.3f} '
                      f'gray-F1={result["gray_f1"]:.3f}', flush=True)
    print(f'RESULTS: {out}', flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description='C++ non-BERT Gray binary classification and k=2 K-means')
    parser.add_argument('--config', default='configs/binary_nonbert.yaml')
    parser.add_argument('--representations', nargs='+', choices=FEATURES, default=list(FEATURES))
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=['logistic', 'random_forest', 'kmeans'])
    parser.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=list(SIZES))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--output-dir')
    parser.add_argument('--data-dir')
    for n in SIZES:
        parser.add_argument(f'--run-dir-{n}')
    args = parser.parse_args(argv)
    run(args.config, representations=args.representations, methods=args.methods,
        sizes=args.sizes, run_dirs={n: getattr(args, f'run_dir_{n}') for n in SIZES},
        data_dir=args.data_dir, output_dir=args.output_dir, check_only=args.check_only)


if __name__ == '__main__':
    main()
