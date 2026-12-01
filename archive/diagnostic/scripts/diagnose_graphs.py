"""Audit the complete raw cohort before any structural reconstruction."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Element
from slices.core import SLICES
from slices.utils_wyckoff import get_space_group_num_from_letter_enc


def periodic_metrics(symbols, edges, images):
    n = len(symbols)
    graph = [[] for _ in symbols]
    nodes = set()
    keys = Counter()
    axes = set()
    translations = Counter()
    for (i, j), image in zip(edges, images, strict=True):
        i, j = int(i), int(j)
        v = tuple(int(x) for x in image)
        neg = tuple(-x for x in v)
        key = min((i, j, *v), (j, i, *neg))
        keys[key] += 1
        graph[i].append((j, np.array(v, dtype=int)))
        graph[j].append((i, np.array(neg, dtype=int)))
        nodes.update((i, j))
        axes.update(k for k, x in enumerate(v) if x)
        translations[str(min(v, neg))] += 1
    potentials = {}
    winding = []
    components = 0
    for start in range(n):
        if start in potentials:
            continue
        components += 1
        potentials[start] = np.zeros(3, dtype=int)
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b, shift in graph[a]:
                expected = potentials[a] + shift
                if b in potentials:
                    winding.append(expected - potentials[b])
                else:
                    potentials[b] = expected
                    queue.append(b)
    simple_pairs = {tuple(sorted((int(i), int(j)))) for i, j in edges if i != j}
    return {
        "n_atoms": n,
        "n_edges": len(edges),
        "mean_degree": 2 * len(edges) / n,
        "simple_density": 2 * len(simple_pairs) / (n * (n - 1)) if n > 1 else 0.0,
        "components": components,
        "nodes_covered": len(nodes),
        "duplicate_edges": sum(c - 1 for c in keys.values()),
        "zero_translation_self_edges": sum(keys[i, i, 0, 0, 0] for i in range(n)),
        "homology_rank": len(edges) - n + components,
        "translation_axes": len(axes),
        "cycle_translation_rank": int(np.linalg.matrix_rank(np.array(winding))) if winding else 0,
        "translation_counts": dict(sorted(translations.items())),
    }


def crystal_system(number):
    if number is None:
        return None
    for cutoff, name in [(2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
                         (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"), (230, "cubic")]:
        if number <= cutoff:
            return name
    raise ValueError(f"Space group out of range {number}")


def strict_grammar(value):
    tokens = value.split(" ")
    start = SLICES._first_element_index(tokens)
    if start is None:
        raise ValueError("no element token")
    if start:
        get_space_group_num_from_letter_enc("".join(tokens[:start]))
    edge_start = next((i for i in range(start, len(tokens)) if tokens[i].isdecimal()), len(tokens))
    atom_tokens = tokens[start:edge_start]
    for symbol in atom_tokens:
        Element(symbol)
    tail = tokens[edge_start:]
    if not tail or len(tail) % 3:
        raise ValueError("edge section is empty or incomplete")
    for a, b, image in zip(tail[::3], tail[1::3], tail[2::3], strict=True):
        if not (a.isdecimal() and b.isdecimal()):
            raise ValueError("edge index is not a nonnegative decimal integer")
        if len(image) != 3 or set(image) - set("+-o"):
            raise ValueError("translation token must contain three +/−/o characters")


def one(parser, raw, data_strings, token_by_id):
    row = {k: v for k, v in raw.items() if k not in ("token_ids", "SLICES_to_first_pad")}
    # Match generate.py, including whitespace left at an interior PAD.
    value = " ".join(token_by_id[i] for i in raw["token_ids"]).replace("<", "").strip()
    row["SLICES"] = value
    row["SLICES_normalized"] = raw["SLICES"]
    row["native_gate_after_whitespace_normalization"] = bool(
        parser.check_SLICES(raw["SLICES"], strategy=4, dupli_check=False, graph_rank_check=True)
    ) if value != raw["SLICES"] else None
    row.update(native_parse=False, strict_syntax=False, native_gate=False, strict_graph=False,
               decode_eligible=False, exact_unseen_trainval=value not in data_strings,
               parse_error=None, grammar_error=None)
    try:
        strict_grammar(value)
        row["strict_syntax"] = True
    except Exception as exc:
        row["grammar_error"] = str(exc)
    try:
        parser.from_SLICES(value, strategy=4, fix_duplicate_edge=False)
        if parser.edge_indices.size and (parser.edge_indices.min() < 0 or parser.edge_indices.max() >= len(parser.atom_symbols)):
            raise ValueError("edge index out of bounds")
        row["native_parse"] = True
        row.update(periodic_metrics(parser.atom_symbols, parser.edge_indices, parser.to_jimages))
        row["composition"] = Composition(Counter(parser.atom_symbols)).reduced_formula
        row["decoded_spacegroup_token"] = parser.space_group_num
        row["prefix_system"] = crystal_system(parser.space_group_num)
        row["strict_graph"] = (
            row["strict_syntax"] and row["components"] == 1 and row["duplicate_edges"] == 0
            and row["zero_translation_self_edges"] == 0 and row["cycle_translation_rank"] == 3
        )
    except Exception as exc:
        row["parse_error"] = f"{type(exc).__name__}: {exc}"
    row["native_gate"] = bool(parser.check_SLICES(value, strategy=4, dupli_check=False, graph_rank_check=True))
    if row["native_gate_after_whitespace_normalization"] is None:
        row["native_gate_after_whitespace_normalization"] = row["native_gate"]
    row["decode_eligible"] = row["native_gate"]
    return row


def choose_pilot(rows, size=100):
    order = lambda r: hashlib.sha256(("SL-MGPT-PILOT-v1:" + r["candidate_id"]).encode()).hexdigest()
    passed = [r for r in rows if r["decode_eligible"]]
    blocked = sorted((r for r in rows if not r["decode_eligible"]), key=order)
    invalid_count = min(len(blocked), max(min(20, size), size - len(passed)))
    picked = blocked[:invalid_count]
    buckets = defaultdict(deque)
    for row in sorted(passed, key=order):
        atoms, edges = row.get("n_atoms", 0), row.get("n_edges", 0)
        buckets[row["crystal_system"], np.searchsorted([5, 10], atoms), np.searchsorted([12, 30], edges)].append(row)
    while len(picked) < size and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(picked) < size:
                picked.append(buckets[key].popleft())
    return sorted(picked, key=order)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                          for k, v in row.items()} for row in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot-size", type=int, default=100)
    args = ap.parse_args()
    raw = [json.loads(line) for line in args.raw.read_text().splitlines()]
    assert len(raw) == len({r["candidate_id"] for r in raw})
    data = set()
    for path in args.data:
        with path.open() as fh:
            data.update(row["SLICES"] for row in csv.DictReader(fh))
    parser = SLICES(relax_model="none")
    token_by_id = {i: token for token, i in json.loads(args.vocab.read_text())["stoi"].items()}
    rows = [one(parser, row, data, token_by_id) for row in raw]
    unique = set()
    for row in rows:
        row["first_exact_in_raw"] = row["SLICES"] not in unique
        unique.add(row["SLICES"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "generation_diagnostics.csv", rows)
    (args.out / "generation_diagnostics.json").write_text(json.dumps(rows, allow_nan=False))
    pilot = choose_pilot(rows, min(args.pilot_size, len(rows)))
    with (args.out / "pilot_manifest.json").open("x") as out:
        json.dump([r["candidate_id"] for r in pilot], out, indent=2)
    print({k: sum(bool(r[k]) for r in rows) for k in ("strict_syntax", "native_parse", "native_gate", "strict_graph")})


if __name__ == "__main__":
    main()
