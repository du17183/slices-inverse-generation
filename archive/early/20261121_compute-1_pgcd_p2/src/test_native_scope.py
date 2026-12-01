"""Show original strict-generator support separately from the explicit 3-D PGCD domain."""
from collections import Counter
from test_common_policy import (
    COUNTS, ROOT, UP, EndpointPolicy, Structure, check, edge_key, encode,
    failures, graph_state, json, native_check, replay, results,
)

cif_result = json.loads((ROOT / "results/cif_graph_cases.json").read_text())
source = json.loads((UP / "0_dataset/cifs_filtered.json").read_text())
raw_cases = Counter()
for case in cif_result["cases"]:
    solid = Structure.from_str(source[case["cif_index_zero_based"]]["cif"], fmt="cif")
    a, b, shifts, _ = solid.get_neighbor_list(case["cutoff_A"], exclude_self=True)
    edges = sorted({edge_key(int(i), int(j), tuple(map(int, v))) for i, j, v in zip(a, b, shifts)})
    atoms = [site.specie.symbol for site in solid]
    words = encode(atoms, edges).split()
    rank = graph_state(atoms, edges, compute_index=False)["periodic_rank"]
    raw_expected = case["official_native_3d_return"]
    check("reconstructed_graph_identity", rank == case["rank"] and len(words) == case["content_len"], case["id"])
    replay(case["id"] + ":raw_native", words, EndpointPolicy(0, native_check), len(words),
           raw_expected, "raw_native", {"rank": rank})
    replay(case["id"] + ":rank3", words, EndpointPolicy(3, native_check), len(words),
           raw_expected and rank >= 3, "rank3", {"rank": rank})
    raw_cases["native_accepts_lower_rank"] += raw_expected and rank < 3
with (ROOT / "results/native_scope_cases.json").open("x") as f:
    json.dump({"checks": dict(COUNTS), "discrepancy": dict(raw_cases), "failures": failures,
               "cases": results, "models_called": 0, "gpu_used": False}, f, indent=2)
print(json.dumps({"tests": dict(COUNTS), "discrepancy": dict(raw_cases), "failures": failures}, indent=2))
if failures:
    raise SystemExit(1)
