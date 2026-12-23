"""Present new result locations to historical plot readers without copying files."""
import re


def add_result_paths(index, read_json, *, loss="mse"):
    """Work on indexed directory or ZIP entries only. Never extract paths."""
    for key in list(index):
        match = re.fullmatch(r"outputs/comparisons/([^/]+)/([^/]+)/runs.json", key)
        if match:
            study, stamp = match.groups()
            base = f"outputs/{study}/{stamp}"
            for name in ("run_info.json", "comparison.csv"):
                source = key.removesuffix("runs.json") + name
                if source in index:
                    index[base + "/" + name] = index[source]
            for member, path in read_json(key).items():
                prefix = "outputs/" + path + "/"
                if prefix + "metadata.json" not in index:
                    continue
                if read_json(prefix + "metadata.json").get("status") != "completed":
                    continue
                for name in ("metrics.json", "predictions.csv"):
                    if prefix + name in index:
                        index[f"{base}/{member}/{name}"] = index[prefix + name]
        elif re.fullmatch(r"outputs/[^/]+/regression/[^/]+/[^/]+/[^/]+/[^/]+/metadata.json", key):
            info = read_json(key)
            exp = info.get("experiment", "")
            if info.get("status") != "completed" or not exp.startswith("study_cpp_n"):
                continue
            if info.get("model") in ("bert", "codebert") and info.get("loss") != loss:
                continue
            prefix = key.removesuffix("metadata.json")
            for name in ("metrics.json", "predictions.csv", "run_info.json"):
                if prefix + name in index:
                    index[f"outputs/{exp}/{info['run_id']}/{name}"] = index[prefix + name]
