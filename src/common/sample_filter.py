"""Select a consistent sample subset for each experiment, without parsing source files.

AST-based experiments exclude unsupported languages automatically. The same
selection is reapplied when recreating predictions from saved checkpoints.
"""
from collections import Counter
import hashlib
import json

from .ast import language_name, parser_for


def ast_required(experiment):
    """Whether the chosen representation or preprocessing needs Tree-sitter."""
    return (experiment.get("features") in ("ast_tokens", "ast_statistics") or
            any(s in ("remove_comments", "normalize_identifiers")
                for s in experiment.get("preprocessing", [])))


def language_id(name):
    """Normalize supported language names; retain other labels for non-AST models."""
    try:
        return language_name(name)
    except ValueError:
        return (name or "").strip().lower().split(" (", 1)[0] or "unknown"


def parser_failure_reason(exc):
    """Classify known parser-availability failures; do not hide programming errors."""
    if isinstance(exc, (ValueError, KeyError, LookupError)):
        return "unsupported_ast_language"
    kind = type(exc).__name__
    if kind == "LanguageNotFoundError":
        return "unsupported_ast_language"
    if kind == "DownloadError":
        return ("unsupported_ast_language"
                if "not in the download manifest" in str(exc)
                else "ast_parser_unavailable")
    if kind in ("DynamicLoadError", "ParserSetupError"):
        return "ast_parser_unavailable"
    return None


def select_samples(groups, experiment, global_languages=()):
    """Return selected samples and per-split reasons/languages for exclusions.

    `languages` under an experiment overrides the project default. `[]` means
    all languages, except languages that cannot be parsed when AST is required.
    """
    selected_names = experiment.get("languages", global_languages) or []
    if isinstance(selected_names, str):
        selected_names = [selected_names]
    if not isinstance(selected_names, (list, tuple)):
        raise ValueError("languages must be a list, e.g. [cpp, python] or []")
    selected_names = sorted({language_id(name) for name in selected_names})
    allowed = set(selected_names)
    needs_ast = ast_required(experiment)

    # A missing Tree-sitter installation is a setup error, not a dataset exclusion.
    if needs_ast:
        try:
            import tree_sitter  # noqa: F401
            import tree_sitter_language_pack  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("AST experiments require: pip install -r requirements-ast.txt") from exc

    output, excluded = {}, {}
    support_cache = {}
    for split, samples in groups.items():
        kept = []
        reasons, languages = Counter(), Counter()
        for sample in samples:
            # Avoid submission JSON reads when no language information is needed.
            if not allowed and not needs_ast:
                kept.append(sample)
                continue
            language = language_id(sample.detected_language())
            if allowed and language not in allowed:
                reason = "language_filter"
            elif needs_ast:
                # Validate every raw label, even when another label has been
                # cached under the same display name (e.g. C/GCC vs C/Clang).
                try:
                    canonical = language_name(sample.detected_language())
                except ValueError:
                    reason = "unsupported_ast_language"
                else:
                    if canonical not in support_cache:
                        try:
                            parser_for(canonical)
                            support_cache[canonical] = None
                        except Exception as exc:
                            problem = parser_failure_reason(exc)
                            if problem is None:
                                raise
                            support_cache[canonical] = problem
                    reason = support_cache[canonical]
            else:
                reason = None
            if reason:
                reasons[reason] += 1
                languages[language] += 1
            else:
                kept.append(sample)
        output[split] = kept
        excluded[split] = {"total": len(samples) - len(kept),
                           "reasons": dict(sorted(reasons.items())),
                           "languages": dict(sorted(languages.items()))}

    summary = {"requested_languages": selected_names,
               "ast_required": needs_ast,
               "before": {k: len(v) for k, v in groups.items()},
               "after": {k: len(v) for k, v in output.items()},
               "excluded": excluded}
    return output, summary


def sample_fingerprints(groups):
    """Stable fingerprints for exact sample IDs and labels in each split."""
    hashes = {}
    for split, samples in groups.items():
        h = hashlib.sha256()
        pairs = ((s["sample_id"], s["rating"]) if isinstance(s, dict) else (s.sample_id, s.rating)
                 for s in samples)
        for sample_id, rating in sorted(pairs):
            h.update(json.dumps([sample_id, rating], ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))
            h.update(b"\n")
        hashes[split] = h.hexdigest()
    return hashes


def dataset_hash(manifest_sha, split_sha, fingerprints):
    payload = {"manifest": manifest_sha, "split": split_sha, "samples": fingerprints}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
