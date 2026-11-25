"""Run: python -m unittest discover -s tests -v"""
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'plots' / 'plot_cpp20000_8color_four_models.py'
spec=importlib.util.spec_from_file_location('plots', SCRIPT)
plots=importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


class TestFourModels(unittest.TestCase):
    def test_zip_windows_path_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'results.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr(r'outputs\color_classification\RUN\run_info.json','{"sample_counts": {"train": 20000}}')
            src=plots.DataSource(path)
            self.assertEqual(src.run_names(plots.CLASS_BASE), ['RUN'])
            self.assertEqual(src.json('outputs/color_classification/RUN/run_info.json')['sample_counts']['train'],20000)
            src.close()

    def test_per_color_metrics_include_zero_support(self):
        actual=np.array([0,0,1,1,1,2])
        predicted=np.array([0,1,1,2,2,1])
        stats=plots.calc_metrics(actual,predicted)
        self.assertEqual(stats['confusion'].sum(),6)
        self.assertAlmostEqual(stats['accuracy'],2/6)
        self.assertEqual(stats['support'][7],0)
        self.assertEqual(stats['f1'][7],0)
        self.assertAlmostEqual(stats['macro_f1'],sum(stats['f1'])/8)
        self.assertAlmostEqual(stats['within_one_color'],1.0)

    def test_duplicate_sample_id_refused(self):
        rows=[{'sample_id':'duplicate','true_color_id':'1','pred_color_id':'0'}]*800
        with self.assertRaisesRegex(ValueError,'duplicate'):
            plots.parse_predictions(rows,'bert')

    def test_non_cpp_refused(self):
        rows=[dict(sample_id=str(i), true_color_id='0',pred_color_id='0',language='Python') for i in range(800)]
        with self.assertRaisesRegex(ValueError,'non-C\\+\\+'):
            plots.parse_predictions(rows,'codebert')

    def test_cross_model_sample_mismatch_refused(self):
        class FakeSource:
            def __init__(self):
                self.csvs={}
                self.jsons={}
            def csv(self,p):return self.csvs[p]
            def json(self,p):return self.jsons[p]
        src=FakeSource()
        for model,_,_ in plots.MODEL_SPECS:
            base=('r/test/random_forest' if model=='random_forest' else 'c/'+model)
            name='actual_color' if model=='random_forest' else 'true_color_id'
            pred='predicted_color' if model=='random_forest' else 'pred_color_id'
            rows=[dict(sample_id=str(i+(1 if model=='codebert' else 0)),
                      **{name:str(i%8), pred:str(i%8)}) for i in range(800)]
            src.csvs[base+'/predictions.csv']=rows
            src.jsons[base+'/metrics.json']={'dataset_id':'dataset123','accuracy':1,'macro_f1_all8':1 if model=='random_forest' else None, 'macro_f1':1}
        with self.assertRaisesRegex(ValueError,'Test sample IDs/order'):
            plots.get_models(src,'c','r','dataset123')

    def test_wrong_dataset_id_rf_refused(self):
        class FakeSource:
            def run_names(self,b):return ['C'] if b==plots.CLASS_BASE else ['R']
            def json(self,p):
                if p.startswith(plots.CLASS_BASE):
                    return {'dataset_id':'one','sample_counts':{'train':20000,'test':800}}
                return {'reference':{'dataset_id':'two','sample_counts':{'train':20000,'test':800}},'language':'C++','input':'raw code'}
            def exists(self,p):return True
        with self.assertRaisesRegex(ValueError,'SAME dataset_id'):
            plots.select_runs(FakeSource(),None,None)

if __name__=='__main__':unittest.main()

class TestRequestedPlots(unittest.TestCase):
    def test_micro_f1_equals_accuracy_for_single_label_multiclass(self):
        actual=np.array([0, 1, 1, 2, 6, 7, 3, 4], dtype=np.int64)
        predicted=np.array([0, 1, 0, 2, 2, 7, 5, 0], dtype=np.int64)
        stats=plots.calc_metrics(actual,predicted)
        self.assertAlmostEqual(stats['accuracy'],.5)
        self.assertAlmostEqual(stats['micro_f1'],stats['accuracy'])
        self.assertLess(stats['macro_f1'],stats['micro_f1'])

    def test_micro_f1_equals_accuracy_even_with_missing_colors(self):
        for predicted in (np.array([0,0,0,0]), np.array([7,7,7,7])):
            stats=plots.calc_metrics(np.array([0,0,0,0]),predicted)
            self.assertAlmostEqual(stats['micro_f1'],stats['accuracy'])

    def test_individual_confusion_exports_and_separate_metric_charts(self):
        actual=np.arange(8,dtype=np.int64)
        predicted=np.array([0,0,2,2,2,2,2,2],dtype=np.int64)
        model_stats=plots.calc_metrics(actual,predicted)
        models={key: {'name':name, 'stats':model_stats}
                for key,name,_ in plots.MODEL_SPECS}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            plots.configure_plot()
            for metric in ('accuracy','macro_f1','micro_f1'):
                image=folder/f'{metric}.png'
                plots.plot_single_score(models,metric,image,72)
                self.assertGreater(image.stat().st_size,500)
            for pct in (False,True):
                image=folder/f'confusion_{pct}.png'
                matrix=folder/f'confusion_{pct}.csv'
                plots.plot_individual_confusion(models['bert'],image,72,pct)
                plots.write_individual_confusion_csv(models['bert'],matrix,pct)
                self.assertGreater(image.stat().st_size,500)
                with matrix.open('r',encoding='utf-8-sig',newline='') as f:
                    import csv
                    rows=list(csv.reader(f))
                self.assertEqual(len(rows),9)
                self.assertEqual(rows[0][1:],list(plots.COLORS))
                if pct:
                    self.assertAlmostEqual(float(rows[1][1]),100.0)
                else:
                    self.assertEqual(int(rows[1][1]),1)
