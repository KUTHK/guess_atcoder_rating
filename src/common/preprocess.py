"""Language-aware source transforms; comments inside strings are preserved."""
from .ast import parse, walk, tokens, statistics


def replace_nodes(code, nodes, value_for):
    raw = code.encode("utf-8")
    replacements = [(node.start_byte, node.end_byte, value_for(node, raw)) for node in nodes]
    for start, end, value in sorted(replacements, reverse=True):
        raw = raw[:start] + value + raw[end:]
    return raw.decode("utf-8")


def apply(code, language, steps=()):
    for step in steps:
        if step == "remove_comments":
            tree = parse(code, language)
            def blanks(node, raw):
                return bytes(10 if b == 10 else 32 for b in raw[node.start_byte:node.end_byte])
            code = replace_nodes(code, (n for n, _ in walk(tree.root_node) if n.type == "comment"), blanks)
        elif step == "normalize_identifiers":
            tree = parse(code, language)
            mapping = {}
            def identifier(node, raw):
                name = raw[node.start_byte:node.end_byte]
                if name not in mapping:
                    mapping[name] = f"var_{len(mapping)}".encode()
                return mapping[name]
            code = replace_nodes(code, (n for n, _ in walk(tree.root_node) if n.type == "identifier"), identifier)
        else:
            raise ValueError(f"Unknown preprocessing step: {step}")
    return code


def represent(sample, experiment):
    code = apply(sample.source(), sample.detected_language() if experiment.get("preprocessing") else "",
                 experiment.get("preprocessing", []))
    feature = experiment.get("features", "tfidf")
    if feature == "ast_tokens":
        return tokens(code, sample.detected_language())
    if feature == "ast_statistics":
        return statistics(code, sample.detected_language())
    if feature in ("tfidf", "code_tokens"):
        return code
    raise ValueError(f"Unknown feature type: {feature}")
