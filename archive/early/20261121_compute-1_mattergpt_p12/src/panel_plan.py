"""Describe coverage of the existing P11 A_RANDOM:20 design without redrawing."""
from collections import defaultdict

import numpy as np

from assets import ROOT, P11, write_json
from offline_inventory import read, table

frame = read(ROOT / "audit/P11_cost_frame.csv")
structure_meta = {r["CIF_ID"]: r for r in read(P11 / "structures/Structure_Deduplication.csv")}
original_stats = next(r for r in read(P11 / "sampling/Sampling_Statistics.csv")
                      if r["design"] == "A_RANDOM" and r["n"] == "20")
cohorts = defaultdict(list)
for r in frame:
    cohorts[r["stratum"]].append(r)
plan = []
for stratum, members in sorted(cohorts.items()):
    median = float(np.median([float(r["proxy_distance"]) for r in members]))
    q75 = float(np.quantile([float(r["proxy_disagreement"]) for r in members], .75))
    for r in members:
        if r["selected"] == "True":
            m = structure_meta[r["CIF_ID"]]
            plan.append({**r, "crystal_system": m["crystal_system"], "space_group_id": m["space_group_id"],
                         "distance_median_in_stratum": median, "disagreement_q75_in_stratum": q75,
                         "near_half": float(r["proxy_distance"]) <= median,
                         "top_disagreement_quartile": float(r["proxy_disagreement"]) >= q75,
                         "authorization":"NOT_AUTHORIZED", "execution_status":"PLAN_ONLY_NO_DFT"})
table(ROOT / "results/A20_existing_panel_plan.csv", plan)
write_json(ROOT / "results/A20_coverage.json", {
    "n":len(plan), "stratum": {v: sum(r["stratum"] == v for r in plan) for v in cohorts},
    "near_half":sum(r["near_half"] for r in plan),
    "far_half":sum(not r["near_half"] for r in plan),
    "top_quartile_proxy_disagreement":sum(r["top_disagreement_quartile"] for r in plan),
    "unique_element_systems": len({r["elements"] for r in plan}),
    "crystal_systems": sorted({r["crystal_system"] for r in plan}),
    "P11_E2_periodic_graph_groups": int(original_stats["n_E2"]),
    "true_crystallographic_prototype_labels": "NOT_AVAILABLE",
    "true_calibrated_uncertainty": "NOT_AVAILABLE",
})
