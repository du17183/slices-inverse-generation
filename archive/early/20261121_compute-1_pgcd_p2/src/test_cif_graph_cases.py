"""Exercise low-rank graph profiles on existing CIF coordinates using a distance shell."""
from collections import Counter
from hashlib import sha256
import random
import warnings

from test_common_policy import (
    COUNTS, GRAMMAR, ROOT, UP, EndpointPolicy, Structure, check, edge_key, encode,
    failures, graph_state, json, native_check, replay, results,
)

archive = UP / "0_dataset/cifs_filtered.json"
rows = json.loads(archive.read_text())
indices = list(range(len(rows)))
random.Random(2601121).shuffle(indices)
thresholds = (1.30, 1.60, 1.90, 2.20, 2.50, 2.80, 3.10, 3.40)
kept = Counter()
screen = Counter()
for i in indices[:96]:
    cif = rows[i]["cif"]
    with warnings.catch_warnings(record=True) as observed_warnings:
        solid = Structure.from_str(cif, fmt="cif")
    screen["CIFs_visited"] += 1
    screen["CIF_read_warnings"] += len(observed_warnings)
    if not solid.is_ordered or len(solid) - 1 not in GRAMMAR.indices.values():
        screen["outside_ordered_vocab_size"] += 1
        continue
    atoms = [site.specie.symbol for site in solid]
    if set(atoms) - GRAMMAR.elements:
        screen["outside_element_vocab"] += 1
        continue
    us, vs, offsets, distances = solid.get_neighbor_list(thresholds[-1], exclude_self=True)
    neighbors = [(int(u), int(v), tuple(map(int, delta)), float(d))
                 for u, v, delta, d in zip(us, vs, offsets, distances)]
    for cutoff in thresholds:
        raw_edges = [(u, v, delta) for u, v, delta, d in neighbors if d <= cutoff]
        if not raw_edges or any(abs(x) > 1 for _, _, delta in raw_edges for x in delta):
            continue
        edges = sorted({edge_key(*e) for e in raw_edges})
        stats = graph_state(atoms, edges, compute_index=False)
        rank = stats["periodic_rank"]
        if rank == 0 or kept[rank] >= 2 or len(stats["used_nodes"]) < len(atoms):
            continue
        text = encode(atoms, edges)
        words = text.split()
        if len(words) > 415:
            continue
        kept[rank] += 1
        replay(f"v402_cif_{i}_distance_{cutoff:.2f}", words, EndpointPolicy(rank),
               len(words), True, "real_cif_distance_shell", {
                   "cif_index_zero_based": i, "cif_sha256": sha256(cif.encode()).hexdigest(),
                   "formula": solid.composition.reduced_formula, "cutoff_A": cutoff,
                   "rank": rank, "components": stats["components"],
                   "official_native_3d_return": native_check(text),
               })
        # At most one example per source structure.
        break
    if kept == {1: 2, 2: 2, 3: 2}:
        break
check("two_distinct_cifs_per_rank", kept == {1: 2, 2: 2, 3: 2}, dict(kept))
out = {"source": str(archive), "thresholds_A": thresholds, "selection_seed": 2601121,
       "ranks": dict(kept), "screen": dict(screen), "checks": dict(COUNTS), "failures": failures,
       "models_called": 0, "gpu_used": False, "cases": results}
with (ROOT / "results/cif_graph_cases.json").open("x") as f:
    json.dump(out, f, indent=2)
print(json.dumps({key: value for key, value in out.items() if key != "cases"}, indent=2))
if failures:
    raise SystemExit(1)
