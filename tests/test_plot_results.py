"""Smoke-test the Matplotlib results viewer using saved CSVs."""

import csv
from pathlib import Path

import pytest

from src.plot_results import newest_run, plot_run


def _write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def test_plot_saves_both_images(tmp_path):
    run = tmp_path / 'outputs' / 'codebert_raw' / '20261113_120000'
    run.mkdir(parents=True)
    _write_csv(run / 'history.csv', ['epoch', 'train_loss', 'valid_loss', 'train_ac', 'valid_ac'],
               [[1, .8, .9, 10, 12], [2, .5, .7, 20, 23]])
    _write_csv(run / 'predictions.csv', ['sample_id', 'user_id', 'label_value', 'pred'],
               [['x', 'a', 1000, 900], ['y', 'b', 1500, 1300]])
    assert newest_run(tmp_path / 'outputs', 'codebert_raw') == run
    figures = plot_run(run, save=True, show=False)
    assert len(figures) == 2
    assert (run / 'view_learning_curves.png').stat().st_size > 1000
    assert (run / 'view_rating_scatter.png').stat().st_size > 1000


def test_plot_during_training(tmp_path):
    _write_csv(tmp_path / 'history.csv', ['epoch', 'train_loss', 'valid_loss', 'train_ac', 'valid_ac'],
               [[1, .8, .9, 10, 12]])
    assert len(plot_run(tmp_path, show=False)) == 1


def test_no_results(tmp_path):
    with pytest.raises(ValueError, match='No plottable'):
        plot_run(tmp_path, show=False)
