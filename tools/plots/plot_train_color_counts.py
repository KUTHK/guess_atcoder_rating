#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AtCoder C++ Train 20,000: eight rating-color class counts.

Input: skill_pipeline project root, outputs folder, analysis_results.zip, or label_distribution.csv.
Output: ordinary/logarithmic/focused bar charts and a CSV. No model training.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

COLORS_EN = ('Gray', 'Brown', 'Green', 'Cyan', 'Blue', 'Yellow', 'Orange', 'Red')
COLORS_JA = ('灰', '茶', '緑', '水', '青', '黄', '橙', '赤')
COLORS_HEX = ('#B3B3B3', '#967050', '#43A047', '#00ACC1', '#2979BE', '#E6B02A', '#EF781F', '#D74B4B')
RANGES = ('0–399', '400–799', '800–1199', '1200–1599', '1600–1999', '2000–2399', '2400–2799', '2800+')
EXPECTED_TRAIN = 20000


def setup_plot():
    for font in ('Noto Sans CJK JP', 'Meiryo', 'Yu Gothic', 'Hiragino Sans', 'Noto Sans Mono CJK JP'):
        try:
            font_manager.findfont(font, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams['font.family'] = font
        break
    plt.rcParams.update({
        'font.size': 11,
        'figure.facecolor': 'white',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.unicode_minus': False,
    })


def _is_candidate(name: str) -> bool:
    n = name.replace('\\', '/').lower()
    return n.endswith('label_distribution.csv') and (
        '/color_raw_rf_cpp20000/' in '/' + n or '/color_classification/' in '/' + n)


def parse_distribution(raw: bytes):
    try:
        content = raw.decode('utf-8-sig')
        reader = csv.DictReader(io.StringIO(content))
        rows = list(reader)
        by_color = {(r.get('Color') or r.get('color')): r for r in rows}
        if not all(x in by_color for x in COLORS_EN):
            return None
        values = np.array([int(by_color[x]['train']) for x in COLORS_EN], dtype=int)
        if np.any(values < 0) or values.sum() != EXPECTED_TRAIN:
            return None
        return values
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None


def load_counts(source: Path):
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f'入力元がありません: {source}')

    candidates = []
    if source.is_file() and source.suffix.lower() == '.csv':
        candidates = [(str(source), source.read_bytes())]
    elif source.is_file() and source.suffix.lower() == '.zip':
        with zipfile.ZipFile(source) as archive:
            candidates = [(n.replace('\\', '/'), archive.read(n)) for n in archive.namelist() if _is_candidate(n)]
    elif source.is_dir():
        paths = []
        # Accept both skill_pipeline root and outputs directory.
        for base in (source / "outputs", source / "outputs/comparisons", source, source / "comparisons"):
            for sub in ('color_raw_rf_cpp20000', 'color_classification'):
                folder = base / sub
                if folder.is_dir():
                    paths.extend(folder.glob('*/label_distribution.csv'))
        candidates = [(p.as_posix(), p.read_bytes()) for p in set(paths)]
    else:
        raise ValueError('入力元はプロジェクトフォルダ、outputsフォルダ、ZIP、またはCSVにしてください')

    # Prefer the dedicated C++ 20,000 Raw-RF run; then the latest completed color experiment.
    candidates.sort(key=lambda row: (int('/color_raw_rf_cpp20000/' in '/' + row[0]), row[0]), reverse=True)
    for name, raw in candidates:
        counts = parse_distribution(raw)
        if counts is not None:
            return counts, name
    raise FileNotFoundError('Train 20,000件の label_distribution.csv が見つかりません。--source に skill_pipeline のルートか analysis_results.zip を指定してください。')


def save_chart(fig, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Buffered output avoids the Windows Path/Matplotlib savefig issue from earlier runs.
    with io.BytesIO() as b:
        fig.savefig(b, format='png', dpi=190, bbox_inches='tight', facecolor='white')
        dest.write_bytes(b.getvalue())
    plt.close(fig)
    print(f'[OK] {dest}')


def full_bar(counts: np.ndarray, dest: Path, *, logarithmic: bool):
    x = np.arange(len(COLORS_EN))
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.bar(x, counts, color=COLORS_HEX, edgecolor='#555e68', linewidth=.55, width=.73, zorder=3)
    ax.set_xticks(x, [f'{name}\n({interval})' for name, interval in zip(COLORS_JA, RANGES)], fontsize=10)
    ax.set_ylabel('学習データの提出件数' + ('（対数目盛）' if logarithmic else ''))
    ax.set_title('C++ 学習データ20,000件：AtCoder色帯別の件数', fontsize=16, pad=17)
    ax.grid(axis='y', color='#e8ebef')
    ax.set_axisbelow(True)

    if logarithmic:
        ax.set_yscale('log')
        ax.set_ylim(20, max(counts)*2.8)
    else:
        ax.set_ylim(0, max(counts)*1.29)
    for i, count in enumerate(counts):
        y = count*1.17 if logarithmic else count + max(counts)*.025
        ax.text(i, y, f'{count:,}\n({count/total:.2%})', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    # # Directly express the most salient imbalance while keeping the visible columns uncluttered.
    # ax.text(.99, .96, f'緑 {counts[2]:,}件 / 赤 {counts[7]:,}件\n約 {counts[2]/counts[7]:.1f} 倍',
    #         transform=ax.transAxes, ha='right', va='top', fontsize=12,
    #         bbox={'boxstyle': 'round,pad=.55', 'facecolor': '#f4f6f8', 'edgecolor': '#d9dfe5'})
    # ax.text(0, -.18, '※ 提出コード件数。AtCoderユーザー人数ではありません。灰（Gray）はRating 0〜399です。',
    #         transform=ax.transAxes, fontsize=9, color='#667381')
    fig.tight_layout()
    save_chart(fig, dest)


def rare_bar(counts: np.ndarray, dest: Path):
    selected = [4, 5, 6, 7]
    values = counts[selected]
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    bars = ax.bar(range(4), values, width=.62, color=[COLORS_HEX[i] for i in selected],
                  edgecolor='#5a6067', linewidth=.65, zorder=3)
    ax.set_xticks(range(4), [f'{COLORS_JA[i]}（{RANGES[i]}）' for i in selected])
    ax.set_ylabel('学習データの提出件数')
    ax.set_title('上位Rating帯の学習データ件数（青〜赤を拡大）', fontsize=15, pad=16)
    ax.set_ylim(0, max(values)*1.23)
    ax.grid(axis='y', color='#ebedf0')
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + max(values)*.03,
                f'{val:,}件（{val/counts.sum():.2%}）', ha='center', fontsize=10, fontweight='bold')
    fig.tight_layout()
    save_chart(fig, dest)


def main(argv=None):
    ap = argparse.ArgumentParser(description='C++ Train 20,000の8色別学習件数をグラフ化')
    ap.add_argument('--source', default='.', help='skill_pipeline、outputs、CSVまたは分析結果ZIP')
    ap.add_argument('--out', default='figures/plots_train_color_counts', help='画像等の保存先')
    args = ap.parse_args(argv)
    counts, metadata_path = load_counts(Path(args.source))
    out = Path(args.out).expanduser().resolve()
    setup_plot()
    print(f'[INPUT] {metadata_path}')
    full_bar(counts, out / '01_train_color_counts.png', logarithmic=False)
    full_bar(counts, out / '02_train_color_counts_log.png', logarithmic=True)
    rare_bar(counts, out / '03_train_high_rating_counts.png')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'train_color_counts.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('color', 'rating_range', 'train_count', 'train_share_percent'))
        for name, band, count in zip(COLORS_EN, RANGES, counts):
            writer.writerow((name, band, int(count), f'{count / counts.sum() * 100:.4f}'))
    print(f'[OK] {out / "train_color_counts.csv"}')
    print(f'[RESULT] Green / Red = {counts[2]/counts[7]:.1f}x')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        print(f'[ERROR] {e}', file=sys.stderr)
        sys.exit(1)
