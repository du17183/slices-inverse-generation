"""Reconcile archived gates without rerunning generated crystal reconstruction."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from periodic_graph_validator import parse_text, validate, duplicate_types


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--parent",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    base=args.parent/"results/baseline"
    graph=json.loads((base/"graph_audit/generation_diagnostics.json").read_text())
    with (base/"graph_audit/native_gate_equivalence.csv").open() as f:
        official={r["candidate_id"]:r for r in csv.DictReader(f)}
    decode={r["candidate_id"]:r for r in map(json.loads,(base/"decode_all/decode_progress.jsonl").read_text().splitlines())}
    assert len(graph)==len(official)==len(decode)==1000
    rows=[]
    for g in graph:
        cid=g["candidate_id"]
        gate=official[cid]
        r=dict(candidate_id=cid,grammar_valid=g["strict_syntax"],native_parse_valid=g["native_parse"],
               official_graph_valid=gate["generate_py_gate"]=="True",official_decode_precheck=gate["decode_workflow_gate"]=="True",
               independent_graph_valid=g["strict_graph"],decode_status=decode[cid]["decode_status"])
        why=[]
        try:
            parsed=parse_text(g["SLICES"])
            r.update(validate(parsed))
            exact, reverse, legal=duplicate_types(parsed.edges)
            r.update(exact_repeated_edge_count=exact,reverse_alias_count=reverse,
                     distinct_translation_multi_pair_count=legal)
            for field in ("index_valid","node_coverage_valid","duplicate_edge_valid","periodic_rank_valid",
                          "connectivity_valid","zero_self_valid"):
                if r.get(field) is False:
                    why.append(field)
            if r.get("lattice_index") and r["lattice_index"] > 1:
                why.append("proper_winding_sublattice")
        except (ValueError, IndexError, KeyError) as exc:
            r["audited_graph_valid"]=False
            why.append(str(exc))
        r["failure_reason"]=" | ".join(why)
        rows.append(r)
    cols=list(dict.fromkeys(key for r in rows for key in r))
    with (args.out/"checker_reconciliation.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,cols)
        w.writeheader()
        w.writerows(rows)
    subset=[r for r in rows if r["official_graph_valid"] and not r["independent_graph_valid"]]
    summary={}
    for name, group in (("all",rows),("official_only",subset),
                        ("old_strict_only",[r for r in rows if r["independent_graph_valid"] and not r["official_graph_valid"]]),
                        ("old_strict",[r for r in rows if r["independent_graph_valid"]])):
        summary[name]=dict(n=len(group),audit_accept=sum(r["audited_graph_valid"] for r in group),
                           statuses=Counter(r["decode_status"] for r in group),
                           winding_indices=Counter(r.get("lattice_index","NA") for r in group),
                           failed_fields=Counter(x for r in group for x in r["failure_reason"].split(" | ") if x),
                           reverse_rows=sum(r.get("reverse_alias_count",0)>0 for r in group),
                           exact_repeat_rows=sum(r.get("exact_repeated_edge_count",0)>0 for r in group))
    (args.out/"checker_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
