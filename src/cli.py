"""Single optional, cross-platform command interface for legacy experiment modules.

Usage: python -m src.cli language-size --dry-run
       python -m src.cli train --experiment codebert_raw
       python -m src.cli index

This adapter does not duplicate training, dataset selection or evaluation logic.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

COMMANDS = {
    "datasets": ("src.prepared", ()),
    "prepare-100": ("src.prepare_100", ()),
    "manifest": ("src.run", ("manifest",)),
    "split": ("src.run", ("split",)),
    "train": ("src.run", ("train",)),
    "compare": ("src.run", ("compare",)),
    "plot": ("src.run", ("plot",)),
    "predict": ("src.run", ("predict",)),
    "halfday": ("src.halfday", ()),
    "language-size": ("src.language_size_study", ()),
    "short512": ("src.short512_study", ()),
    "binary": ("src.binary_rating", ()),
    "binary-nonbert": ("src.binary_nonbert", ()),
    "classify": ("src.classify_colors", ()),
    "cluster": ("src.cluster", ()),
    "cluster-sizes": ("src.cluster_sizes", ()),
    "cluster-matrix": ("src.cluster_matrix", ()),
    "rmae": ("src.codebert_rmae_regression", ()),
    "raw-cpp": ("src.raw_cpp20000_regression", ()),
    "raw-color": ("src.raw_cpp20000_color_rf", ()),
    "raw-sizes": ("src.raw_cpp_sizes_regression", ()),
    "index": ("src.experiment_index", ()),
}


def main(argv=None) -> int:
    items = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="AtCoder research experiments")
    parser.add_argument("command", choices=tuple(COMMANDS))
    if not items or items[0] in ("-h", "--help"):
        parser.print_help()
        return 0 if items else 2
    # Parse only the command; pass --help and all other arguments directly to
    # the underlying experiment module without interpreting them here.
    command = parser.parse_args(items[:1]).command
    module, prefix = COMMANDS[command]
    return subprocess.call([sys.executable, "-m", module, *prefix, *items[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
