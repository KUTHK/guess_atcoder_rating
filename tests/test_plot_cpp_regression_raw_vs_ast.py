"""Synthetic tests do not require source files or GPU."""
import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from tools.plots.plot_cpp_regression_raw_vs_ast import DatasetSource, PlotError, load_all, load_run, normalize_member, rmae_baseline_mae, SIZES, MODELS, FEATURES


def fixture_files():
    files={}
    labels=[0.0,500.0,900.0,1200.0]
    pred=[200.0,450.0,800.0,1320.0]
    mae=float(np.mean(np.abs(np.array(labels)-np.array(pred))))
    rmse=float(np.sqrt(np.mean((np.array(labels)-np.array(pred))**2)))
    median = float(np.mean(np.abs(np.array(labels)-500.0)))
    for n in SIZES:
        for model in MODELS:
            for rep in FEATURES:
                if rep=='raw' and model in ('Ridge','Random Forest'):
                    key='ridge' if model=='Ridge' else 'random_forest'
                    prefix=f'outputs/raw_cpp_sizes_regression/20260101_000000/n{n}/{key}/'
                    metrics=dict(dataset_id=f'ds{n}',test_mae=mae,test_rmse=rmse,test_spearman=.8)
                    header=['sample_id','actual_rating','predicted_rating']
                    csvrows=[{'sample_id':f'x{i}','actual_rating':l,'predicted_rating':p} for i,(l,p) in enumerate(zip(labels,pred))]
                else:
                    if model in ('Ridge','Random Forest'):
                        key='ast_ridge' if model=='Ridge' else 'ast_random_forest'
                        prefix=f'outputs/study_cpp_n{n}_base__{key}/20260101_000000/'
                    else:
                        key=model.lower()+'_'+('raw' if rep=='raw' else 'ast_tokens')
                        prefix=f'outputs/study_cpp_n{n}_L256__{key}/20260101_000000/'
                    metrics={'test':{'mae':mae,'rmse':rmse,'spearman':.8}}
                    files[prefix+'run_info.json']=json.dumps({'dataset_id':f'ds{n}'})
                    header=['sample_id','label_value','pred']
                    csvrows=[{'sample_id':f'x{i}','label_value':l,'pred':p} for i,(l,p) in enumerate(zip(labels,pred))]
                files[prefix+'metrics.json']=json.dumps(metrics)
                sio=io.StringIO();writer=csv.DictWriter(sio,fieldnames=header);writer.writeheader();writer.writerows(csvrows)
                files[prefix+'predictions.csv']=sio.getvalue()
    sio=io.StringIO();writer=csv.DictWriter(sio,fieldnames=['model','train_size','test_mae']);writer.writeheader()
    for n in SIZES: writer.writerow({'model':'median_baseline','train_size':n,'test_mae':median})
    files['outputs/raw_cpp_sizes_regression/20260101_000000/comparison.csv']=sio.getvalue()
    return files


class RegressionPlotTests(unittest.TestCase):
    def test_normalize_windows_zip_path(self):
        self.assertEqual(normalize_member('analysis_export\\outputs\\study_cpp_n20000_x\\metrics.json'),
                         'outputs/study_cpp_n20000_x/metrics.json')

    def test_folder_load_all_and_rmae(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for key,txt in fixture_files().items():
                f=root/key;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(txt,encoding='utf8')
            with DatasetSource(root) as source:
                runs=load_all(source)
                self.assertEqual(len(runs),24)
                self.assertEqual(len(runs[20000,'BERT','raw'].sample_ids),4)
                baseline=rmae_baseline_mae(source,20000)
                self.assertAlmostEqual(runs[20000,'Ridge','raw'].metrics['rmae'],
                                       runs[20000,'Ridge','raw'].metrics['mae']/baseline)

    def test_windows_style_zip_load_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=Path(tmp)/'analysis_results.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for key,txt in fixture_files().items():
                    z.writestr('analysis_export\\'+key.replace('/','\\'),txt)
            with DatasetSource(archive) as src:
                runs=load_all(src)
                self.assertEqual(len(runs),24)

    def test_detect_mismatched_dataset_ids(self):
        files=fixture_files()
        key='outputs/raw_cpp_sizes_regression/20260101_000000/n20000/ridge/metrics.json'
        bad=json.loads(files[key]);bad['dataset_id']='WRONG';files[key]=json.dumps(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for key,txt in files.items():
                f=root/key;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(txt,encoding='utf8')
            with DatasetSource(root) as src:
                with self.assertRaisesRegex(PlotError,'dataset_id'):
                    load_all(src)

    def test_detect_mismatched_test_labels(self):
        files=fixture_files()
        key='outputs/study_cpp_n20000_L256__bert_ast_tokens/20260101_000000/predictions.csv'
        files[key]=files[key].replace('x0,0.0,200.0','x0,999.0,200.0')
        # The saved MAE mismatch should be detected before cross-model label check.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,txt in files.items():
                f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(txt,encoding='utf8')
            with DatasetSource(root) as src:
                with self.assertRaisesRegex(PlotError,'MAE disagrees'):
                    load_all(src)


if __name__=='__main__': unittest.main()

# Extra plot tests: the two representations must be generated as independent figures.
class IndependentChartsTests(unittest.TestCase):
    def test_model_palette_stable_across_representations(self):
        from tools.plots.plot_cpp_regression_raw_vs_ast import MODEL_COLORS, MODELS
        self.assertEqual(set(MODEL_COLORS), set(MODELS))
        self.assertEqual(len(set(MODEL_COLORS.values())), 4)

    def test_independent_bar_and_scatter_and_histogram(self):
        from tools.plots.plot_cpp_regression_raw_vs_ast import (
            plot_metric_comparison, plot_size_trends, plot_scatter, plot_error_hist,
            MODEL_COLORS, set_plot_style,
        )
        import matplotlib.pyplot as plt
        files = fixture_files()
        set_plot_style()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, value in files.items():
                dest = root / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(value, encoding='utf-8')
            with DatasetSource(root) as source:
                runs = load_all(source, sizes=(20000,))
            output = root / 'charts'
            for rep in FEATURES:
                rep_only_runs = {(20000, m, rep): runs[20000, m, rep] for m in MODELS}
                plot_metric_comparison(rep_only_runs, 20000, rep, 'mae', output / rep / 'mae.png')
                plot_size_trends(rep_only_runs, (20000,), rep, 'rmse', output / rep / 'rmse.png')
                run = rep_only_runs[20000, 'BERT', rep]
                fig, ax = plt.subplots()
                plot_scatter(ax, run, 20000)
                self.assertEqual(ax.collections[0].get_facecolors()[0].shape[0], 4)
                from matplotlib.colors import to_rgba
                self.assertTrue(np.allclose(ax.collections[0].get_facecolors()[0][:3], to_rgba(MODEL_COLORS['BERT'])[:3]))
                plt.close(fig)
                plot_error_hist(run, 20000, output / rep / 'hist.png')
                self.assertTrue((output / rep / 'mae.png').stat().st_size > 1000)
                self.assertTrue((output / rep / 'rmse.png').stat().st_size > 1000)
                self.assertTrue((output / rep / 'hist.png').stat().st_size > 1000)


class FittedLineTests(unittest.TestCase):
    def test_fit_exact_line(self):
        from tools.plots.plot_cpp_regression_raw_vs_ast import fit_regression_line
        x = np.array([0.0, 400.0, 800.0, 1200.0])
        y = 0.72 * x + 150.0
        slope, intercept = fit_regression_line(x, y)
        self.assertAlmostEqual(slope, 0.72)
        self.assertAlmostEqual(intercept, 150.0)

    def test_fit_rejects_constant_or_insufficient_x(self):
        from tools.plots.plot_cpp_regression_raw_vs_ast import fit_regression_line
        self.assertIsNone(fit_regression_line(np.ones(4), np.arange(4.0)))
        self.assertIsNone(fit_regression_line(np.array([100.]), np.array([99.])))
        self.assertIsNone(fit_regression_line(np.array([1.,np.nan]), np.array([2.,3.])))

    def test_scatter_has_ideal_and_fitted_lines_in_model_color(self):
        from tools.plots.plot_cpp_regression_raw_vs_ast import Run, plot_scatter, MODEL_COLORS
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        run = Run(20000,'BERT','raw','unused','ds', ['a','b','c'],
                  np.array([0.,500.,1000.]), np.array([100.,400.,700.]),
                  {'mae':100.,'spearman':1.0})
        fig, ax = plt.subplots()
        try:
            plot_scatter(ax,run,20000)
            self.assertEqual(len(ax.lines),2)
            self.assertEqual(ax.lines[0].get_linestyle(),'--')
            self.assertTrue(np.allclose(to_rgba(ax.lines[1].get_color()),
                                        to_rgba(MODEL_COLORS['BERT'])))
            self.assertTrue(any('Fit: y =' in s.get_text() for s in ax.get_legend().get_texts()))
        finally:
            plt.close(fig)
