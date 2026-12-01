"""Test whether a positive universal voltage-rank budget can share the native EOS domain."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from slices.core import SLICES
from periodic_graph_validator import LABELS, edge_key, graph_state, parse_text
from prefix_graph_state import TokenGrammar
from common_policy import CommonPolicyPrefix, EndpointPolicy

root = Path(os.environ["P3_ROOT"])
bank = Path(os.environ["BANK"])
p2 = Path(os.environ["P2"])
up = bank / "upstream/MatterGPT"
vocab = json.loads((up / "1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"]
grammar = TokenGrammar(set(vocab))
checker = SLICES(relax_model="none")
p2_cif = json.loads((p2 / "results/cif_graph_cases.json").read_text())
raw_cifs = json.loads((up / "0_dataset/cifs_filtered.json").read_text())
label_by_shift = {v: k for k, v in LABELS.items()}


def native(text, seed):
    """Do not let the native lattice-basis routine advance the caller RNG."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return bool(checker.check_SLICES(text, strategy=4, dupli_check=True))
    finally:
        np.random.set_state(state)


@lru_cache(maxsize=1024)
def locked_native(text):
    tag = sha256(text.encode()).digest()
    return native(text, int.from_bytes(tag[:4], byteorder="little"))


def cif_graph(c):
    idx = c["cif_index_zero_based"]
    cif = raw_cifs[idx]["cif"]
    assert sha256(cif.encode()).hexdigest() == c["cif_sha256"]
    structure = Structure.from_str(cif, fmt="cif")
    a, b, offsets, _ = structure.get_neighbor_list(c["cutoff_A"], exclude_self=True)
    edges = sorted({edge_key(int(i), int(j), tuple(map(int, v))) for i, j, v in zip(a, b, offsets)})
    words = [site.specie.symbol for site in structure]
    for i, j, d in edges:
        words.extend((str(i), str(j), label_by_shift[d]))
    opened = " ".join(words)
    assert sha256(opened.encode()).hexdigest() == c["text_sha256"]
    return opened


def replay(text, horizon):
    ranks = {}
    words = text.split(" ")
    mask_matches = Counter()
    for minimum in (0, 3):
        endpoint = EndpointPolicy(minimum, locked_native)
        arms = {arm: CommonPolicyPrefix(grammar, endpoint, arm, horizon) for arm in ("A0", "A1", "A2", "A3")}
        failure = {}
        for index, word in enumerate(words):
            masks = {arm: state.allowed() for arm, state in arms.items() if arm not in failure}
            if minimum == 0:
                assert masks["A0"] == masks["A2"] and masks["A1"] == masks["A3"]
                mask_matches["each_prefix_both_comparisons"] += 1
            for arm, allowed in masks.items():
                if word not in allowed:
                    failure[arm] = {"token_index": index, "token": word}
                else:
                    arms[arm].append(word)
        ranks[str(minimum)] = {
            arm: {"first_mask_rejection": failure.get(arm), "terminal": (False if arm in failure else
                states.accepted_at_length_cap() if horizon == len(words) else "<" in states.allowed())}
            for arm, states in arms.items()
        }
    return ranks, mask_matches


samples = [
    ("K4_zero_periodic_voltage_rank",
     "Si Si Si Si 0 1 +oo 0 2 o+o 0 3 oo+ 1 2 -+o 1 3 -o+ 2 3 o-+",
     "constructed quotient graph, not a recovered 3D structure"),
]
samples.extend((c["id"], cif_graph(c), "P2 alternative neighbor graph from frozen CIF")
               for c in p2_cif["cases"])
with (up / "0_dataset/train_data.csv").open() as f:
    import csv
    text = list(csv.DictReader(f))[278]["SLICES"].strip()
samples.append(("original_train_line_280", text, "frozen v4.0.2 exact sequence, two components"))

r = []
counts = Counter()
for name, text, src in samples:
    g = parse_text(text)
    metrics = graph_state(g.symbols, g.edges)
    seed_results = [native(text, i) for i in range(12)]
    before = np.random.get_state()
    native_result = locked_native(text)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    results = {}
    for label, horizon in (("production_limit", 415), ("tight_content_budget", len(text.split()))):
        observed, masks = replay(text, horizon)
        counts.update(masks)
        assert all(v["terminal"] == native_result for v in observed["0"].values()), (name, observed)
        results[label] = observed
    r.append({"case": name, "provenance": src, "text": text, "rank": metrics["periodic_rank"],
              "ordinary_cycle_rank": metrics["homology_rank_unique"], "n_components": metrics["components"],
              "lattice_index": metrics["lattice_index"], "n_tokens": len(text.split()), "native": native_result,
              "native_True_across_seeds_of_12": sum(seed_results), "tests": results})
assert r[0]["rank"] == 0 and r[0]["native"] and r[0]["native_True_across_seeds_of_12"] == 12
assert r[-1]["n_components"] == 2 and r[-1]["native"]
assert any(x["rank"] < 3 and x["native"] for x in r[1:-1])
out = {
    "production_gate": "STOP",
    "reason": "Shared native EOS admits periodic ranks 0 through 3 in controls. No reliable conditional lower rank contract is available. Positive global floor changes support; floor zero makes rank contrasts exactly identical.",
    "best_safe_universal_periodic_rank_floor": 0,
    "universal_ordinary_cycle_rank_floor": 3,
    "zero_floor_pairwise_mask_checks": counts["each_prefix_both_comparisons"] * 2,
    "model_forwards": 0,
    "cases": r,
}
with (root / "audit/rank_gate.json").open("x") as f:
    json.dump(out, f, indent=2, allow_nan=False)
print(json.dumps({key: val for key, val in out.items() if key != "cases"}, indent=2))
