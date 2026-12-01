"""Count descriptive evidence for quality preference labels, without building training data."""
import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, required=True)
    ap.add_argument("--decodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bandgap", type=Path)
    args = ap.parse_args()
    inputs = {r["candidate_id"]: r for r in json.loads(args.graphs.read_text())}
    results = [json.loads(line) for line in args.decodes.read_text().splitlines()]
    data = [{**inputs[r["candidate_id"]], **r} for r in results]
    groups = defaultdict(list)
    counts = Counter()
    out = {}
    for row in data:
        counts[row["decode_status"]] += 1
        if row["native_parse"] and not row["native_gate"]:
            counts["native_graph_failure_on_parsed"] += 1
            counts["native_graph_failure_on_parsed_with_uncovered"] += row["nodes_covered"] != row["n_atoms"]
        if row["decode_status"] != "FULL_STRUCTURE_RETURNED":
            continue
        if "eform_ml_per_atom" in row and "quotient_species_isomorphic" in row:
            key = row["target_eform"], row["target_bandgap"], row["crystal_system"]
            groups[key].append(row)
    bandgap = {}
    if args.bandgap:
        bandgap = {r["candidate_id"]:r["abs_error_eV"]
                   for r in map(json.loads,args.bandgap.read_text().splitlines())
                   if r["scope"]=="generated_endpoint" and r["status"]=="PASS"}
    with_bandgap = Counter()
    pair_counts = Counter()
    comparisons = 0
    # Coarse direction only, with no margin fitted to the observed results.
    for group in groups.values():
        for a, b in itertools.combinations(group, 2):
            if a["SLICES"] == b["SLICES"]:
                pair_counts["same_literal_excluded"] += 1
                continue
            comparisons += 1
            metrics = []
            for row in (a,b):
                metrics.append(np.array([
                    float(not row["quotient_species_isomorphic"]),
                    float(row["short_distance_flag"] or row["abnormal_lattice"]),
                    abs(row["eform_ml_per_atom"] - row["target_eform"]),
                ]))
            delta = metrics[0] - metrics[1]
            pair_counts["one_dominates" if np.any(delta) and (np.all(delta >= 0) or np.all(delta <= 0))
                        else "tradeoff_or_tie"] += 1
            if a["candidate_id"] in bandgap and b["candidate_id"] in bandgap:
                delta4 = np.append(delta,bandgap[a["candidate_id"]]-bandgap[b["candidate_id"]])
                with_bandgap["one_dominates" if np.any(delta4) and (np.all(delta4 >= 0) or np.all(delta4 <= 0))
                             else "tradeoff_or_tie"] += 1
            if np.sign(delta[0] or delta[1]) * np.sign(delta[2]) < 0:
                pair_counts["geometry_or_topology_vs_eform_tradeoff"] += 1
    out["counts"] = dict(counts)
    out["well_observed_terminal_rows"] = sum(map(len,groups.values()))
    out["task_and_system_groups"] = len(groups)
    out["pair_count"] = comparisons
    out["pair_label_counts"] = dict(pair_counts)
    if bandgap:
        out["additional_bandgap_proxy_qualifies"] = len(bandgap)
        out["pair_counts_with_bandgap_axis"] = dict(with_bandgap)
    out["pair_measurements"] = ["species quotient topology loss", "short or abnormal geometry flag", "NequIP Eform target error"]
    out["limits"] = ["descriptive only", "contains correlated pairs", "primary pair counts omit bandgap; additional counts use JARVIS ALIGNN proxy only", "no external quality agreement"]
    with args.out.open("x") as result:
        json.dump(out,result,indent=2)


if __name__ == "__main__":
    main()
