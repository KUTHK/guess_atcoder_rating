"""Locate the source-code directory used by compact manifests.

A manifest contains submission IDs and ratings, not the .txt code or .json
language metadata.  Both preparation and training must resolve the same root.
"""
from pathlib import Path


def resolve_data_dir(project_root, config, override=None):
    requested = override if override is not None else config.get("data_dir", "data")
    if not isinstance(requested, str) or not requested.strip():
        raise ValueError("data_dir must be a nonempty directory path")
    directory = Path(requested).expanduser()
    if not directory.is_absolute():
        directory = Path(project_root) / directory
    directory = directory.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {directory}\n"
            "The compact manifest does not contain source code or submission metadata.\n"
            "Set data_dir in configs/halfday.yaml to the directory holding contest "
            "folders (abc100/metadata.json, abc100/<user>/<submission>.txt/.json), "
            "or pass --data-dir PATH. Nothing was deleted."
        )
    return directory
