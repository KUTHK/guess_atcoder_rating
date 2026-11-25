import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from tools.plots.plot_train_color_counts import load_counts, parse_distribution, main


class TestTrainColorCounts(unittest.TestCase):
    def setUp(self):
        self.data = ('Color,train,valid,test\n'
                     'Gray,3736,154,133\nBrown,3850,145,134\nGreen,5352,218,222\n'
                     'Cyan,3677,123,168\nBlue,2149,110,75\nYellow,1059,45,58\n'
                     'Orange,121,3,9\nRed,56,2,1\n').encode()

    def test_distribution(self):
        counts = parse_distribution(self.data)
        self.assertEqual(counts.sum(), 20000)
        self.assertEqual(counts[2], 5352)
        self.assertEqual(counts[7], 56)

    def test_invalid_train_size(self):
        self.assertIsNone(parse_distribution(self.data.replace(b'Gray,3736', b'Gray,3735')))

    def test_win_zip_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            z = base / 'data.zip'
            with zipfile.ZipFile(z, 'w') as f:
                f.writestr(r'outputs\color_raw_rf_cpp20000\r1\label_distribution.csv', self.data)
            values, name = load_counts(z)
            np.testing.assert_array_equal(values, [3736,3850,5352,3677,2149,1059,121,56])
            self.assertTrue(name.endswith('label_distribution.csv'))
            out = base / 'charts'
            main(['--source', str(z), '--out', str(out)])
            self.assertEqual(len(list(out.glob('*.png'))), 3)
            self.assertTrue((out / 'train_color_counts.csv').exists())

    def test_dir_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            folder = project / 'outputs' / 'color_raw_rf_cpp20000' / 'test123'
            folder.mkdir(parents=True)
            (folder / 'label_distribution.csv').write_bytes(self.data)
            counts, _ = load_counts(project)
            self.assertEqual(counts[7], 56)


if __name__ == '__main__':
    unittest.main()
