"""Read-only audit of the frozen records, preserving the original fold assignments."""
import csv
import json
import math
import os
import warnings
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition, Structure
from periodic_graph_validator import edge_key, graph_state, neg, parse_text

root = Path(os.environ["P3_ROOT"])
bank = Path(os.environ["BANK"])
p1 = Path(os.environ["P1"])
upstream = bank / "upstream/MatterGPT"
paths = bank / "p15_20261120/configs"
manifest = json.loads((paths / "split_manifest_v2.json").read_text())
cif_source = upstream / "0_dataset/cifs_filtered.json"
cifs = json.loads(cif_source.read_text())
vocab_path = upstream / "1_train_generate/model/eform_bandgap_vocab.json"
vocab = json.loads(vocab_path.read_text())["stoi"]
assert vocab == {word: i for i, word in enumerate(sorted(set(manifest["vocab"])))}
assert len(vocab) == 183 and manifest["block_size"] == 415

old_rows = {}
for split in ("train", "val"):
    with (upstream / f"0_dataset/{split}_data.csv").open() as f:
        old_rows[split] = list(csv.DictReader(f))
p1_rows_path = p1 / "pgcd/results/prefix_rows.jsonl"
p1_rows = {(r["split"], r["source_line"] - 2): r for r in map(json.loads, p1_rows_path.read_text().splitlines())}
donor = bank / "results/baseline/reference_controls"
receipts = {x["candidate_id"]: x for x in map(json.loads, (donor / "decode/decode_progress.jsonl").read_text().splitlines())}
matches = {x["candidate_id"]: x for x in json.loads((donor / "match.json").read_text())}
ref = {}
for record in json.loads((donor / "manifest.json").read_text()):
    item_id = record["candidate_id"]
    ref[record["SLICES"].strip()] = (receipts[item_id], matches[item_id])

fields = ("formation_energy_per_atom", "band_gap")


def describe(values):
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    map(float, np.quantile(values, [0, .05, .25, .5, .75, .95, 1])),
                    strict=True))


def oriented_graph(parsed):
    out = nx.DiGraph()
    for i, item in enumerate(parsed.symbols):
        out.add_node(i, kind="site_" + item)
    for i, (u, v, d) in enumerate(sorted({edge_key(*e) for e in parsed.edges})):
        for sign, start, end, delta in ((0, u, v, d), (1, v, u, neg(d))):
            edge = (i, sign)
            out.add_node(edge, kind="volt_" + str(delta))
            out.add_edge(start, edge)
            out.add_edge(edge, end)
    return out


rows_by_formula = defaultdict(list)
identity_rows = {}
results = {}
basis_validation = [r for r in manifest["structure_basis_checks"] if not (
    r["reversed_sites_match"] and r["primitive_match"])]
assert not basis_validation
warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")
for split in ("train", "val", "test"):
    csv_path = paths / f"{split}.csv"
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    groups = [g for g in manifest["groups"] if g["split"] == split]
    assert len(groups) == len(rows) == manifest["per_split"][split]
    labels = {name: [] for name in fields}
    missing = Counter({name: 0 for name in fields})
    nonfinite = Counter({name: 0 for name in fields})
    ranks, components, atoms, lengths, edges, element_counts = (Counter() for _ in range(6))
    references, rank_sizes = Counter(), Counter()
    total_text, malformed, out_of_vocab, truncation = Counter(), 0, 0, 0
    for row, group in zip(rows, groups, strict=True):
        cid = group["representative"]
        alias = next(alias for alias in group["original_alias_rows"] if alias[0] == cid)
        _, old_fold, index = alias
        assert row == old_rows[old_fold][index], (split, cid, alias)
        literal = row["SLICES"].strip()
        total_text[literal] += 1
        words = literal.split(" ")
        out_of_vocab += not(set(words) <= vocab.keys())
        truncation += len(words) > 415
        for name in fields:
            if not row[name].strip():
                missing[name] += 1
                continue
            label = float(row[name])
            nonfinite[name] += not math.isfinite(label)
            if math.isfinite(label):
                labels[name].append(label)
        parsed = parse_text(literal)
        g = graph_state(parsed.symbols, parsed.edges, compute_index=False)
        old = p1_rows[old_fold, index]
        assert (len(words), g["periodic_rank"], g["components"]) == (old["n_tokens"], old["rank"], old["components"])
        malformed += not old["strict"]
        ranks[g["periodic_rank"]] += 1
        components[g["components"]] += 1
        lengths[len(words)] += 1
        atoms[len(parsed.symbols)] += 1
        edges[len(parsed.edges)] += 1
        rank_sizes[(g["periodic_rank"], g["components"])] += 1
        element_counts.update(parsed.symbols)
        formula = Composition(Counter(parsed.symbols)).element_composition.reduced_formula
        rows_by_formula[formula].append((cid, split, literal))
        identity_rows[cid] = (split, sha256(literal.encode()).hexdigest())
        if literal in ref:
            rec, match = ref[literal]
            references.update({"available": 1, "stage1": rec["stages_returned"] >= 1,
                               "stage2": rec["stages_returned"] >= 2,
                               "full_structure_returned": rec["decode_status"] == "FULL_STRUCTURE_RETURNED",
                               "nequip_converged": rec["relax_converged"] is True,
                               "final_structure_match": match["crystal_match"] is True})
    results[split] = {
        "rows": len(rows), "unique_literal_rows": len(total_text),
        "exact_repeat_rate": (len(rows) - len(total_text)) / len(rows),
        "csv_sha256": sha256(csv_path.read_bytes()).hexdigest(),
        "n_atoms": dict(sorted(atoms.items())), "tokens": dict(sorted(lengths.items())),
        "graph_edges": dict(sorted(edges.items())), "element_site_counts": dict(sorted(element_counts.items())),
        "n_distinct_elements": len(element_counts), "rank": dict(ranks), "connected_components": dict(components),
        "rank_components_joint": {f"r{r}_c{k}": n for (r, k), n in sorted(rank_sizes.items())},
        "label_quantiles": {key: describe(v) for key, v in labels.items()},
        "zero_band_gap": labels["band_gap"].count(0.0), "missing_labels": dict(missing), "nonfinite_labels": dict(nonfinite),
        "token_outside_vocab": out_of_vocab, "content_over_415": truncation,
        "strict_official_SLICES_P1_reused": len(rows) - malformed,
        "reference_reconstruction_existing_subset": {k: int(n) for k, n in references.items()},
    }

structural, isomorphic, across_formula, exact = [], [], [], []
physical = StructureMatcher(.2, .3, 5, primitive_cell=True, scale=True,
                            attempt_supercell=False, comparator=ElementComparator())
pair_count = Counter()
for formula, group in sorted(rows_by_formula.items()):
    if len(group) < 2:
        continue
    if len({fold for _, fold, _ in group}) > 1:
        across_formula.append({"formula": formula, "fold_n": dict(Counter(fold for _, fold, _ in group))})
    structures = {}
    voltages = {}
    for (ida, sa, a), (idb, sb, b) in combinations(group, 2):
        pair_count["total_same_formula"] += 1
        pair_count["cross_fold_same_formula"] += sa != sb
        pair = {"cif_indices": [ida, idb], "folds": [sa, sb], "formula": formula}
        if a == b:
            exact.append(pair)
        for i, txt in ((ida, a), (idb, b)):
            if i not in structures:
                structures[i] = Structure.from_str(cifs[i]["cif"], fmt="cif")
                voltages[i] = oriented_graph(parse_text(txt))
        if physical.fit(structures[ida], structures[idb]):
            structural.append(pair)
        if nx.is_isomorphic(voltages[ida], voltages[idb], node_match=lambda x, y: x["kind"] == y["kind"]):
            isomorphic.append(pair)
reference_coverage = sum(r["reference_reconstruction_existing_subset"].get("available", 0) for r in results.values())
assert len(identity_rows) == 2379
assert all(result["token_outside_vocab"] == 0 and result["content_over_415"] == 0 for result in results.values())
report = {
    "raw_release_count": len(cifs), "frozen_effective_count": len(identity_rows),
    "raw_matching_pairs_removed_by_P15": manifest["matching_structure_pairs"],
    "p15_original_base_invariance_checks": len(manifest["structure_basis_checks"]),
    "split_manifest_sha256": sha256((paths / "split_manifest_v2.json").read_bytes()).hexdigest(),
    "splits": results, "pair_counts": dict(pair_count),
    "exact_pair_matches": exact, "primitive_scaled_structure_matches": structural,
    "absolute_voltage_quotient_isomorphisms": isomorphic, "cross_fold_reduced_formula": across_formula,
    "reconstruction_reference_controls_available": reference_coverage,
    "method_scope": "Coordinates used for StructureMatcher. Exact quotient preserves each voltage, does not test arbitrary vertex gauge/GL(3,Z). Formula sharing not assumed to be structural leakage. No new reconstruction.",
}
for name, obj in (
    ("dataset_audit.json", report),
    ("tokenizer_audit.json", {"vocab_sha256": sha256(vocab_path.read_bytes()).hexdigest(),
        "vocabulary": len(vocab), "context": 415, "start_token_id": vocab[">"], "pad_eos_token_id": vocab["<"],
        "split_manifest_map_exact": True, "identity": "strip then literal single-space split",
        "max_examples_current": {s: max(d["tokens"]) for s, d in results.items()}}),
):
    with (root / "audit" / name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
print(json.dumps({"structure_matches": structural, "graph_equal": isomorphic, "cross_formula": len(across_formula),
                  "formula_pair_counts": dict(pair_count), "counts": {s: d["rows"] for s, d in results.items()}}, indent=2))
