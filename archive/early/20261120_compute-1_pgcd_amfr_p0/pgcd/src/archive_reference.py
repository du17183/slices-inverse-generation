"""Audit frozen baseline raw strings; these are never admitted as new P0 arms."""
import json
import os
import csv
from collections import Counter
from pathlib import Path
from slices.core import SLICES
from periodic_graph_validator import parse_text, graph_state

root=Path(os.environ["ROOT"])
base=Path(os.environ["BANK"])/"results/baseline"
metrics=Counter()
results=[]
decoder=SLICES(relax_model="none")
meta={row["candidate_id"]:row for row in csv.DictReader((base/"decode_results.csv").open())}
for raw in map(json.loads,(base/"generated_candidates.jsonl").open()):
    text=raw["SLICES_to_first_pad"]
    rec={"id":raw["candidate_id"],"raw_content":text,"syntax":False,"raw_graph":False,"canonical_graph":False,
         "candidate_seed":raw["seed"],"batch_index":raw["batch_index"],"n_sampled_tokens":raw["n_sampled_tokens"]}
    try:
        g=parse_text(text)
        s=graph_state(g.symbols,g.edges)
        rec.update(syntax=True,components=s["components"],periodic_rank=s["periodic_rank"],
                   duplicate_edges=s["duplicate_edges"],n_edges=len(g.edges),n_atoms=len(g.symbols),
                   node_coverage=len(s["used_nodes"])/len(g.symbols))
        rec["raw_native"]=bool(decoder.check_SLICES(text, strategy=4,dupli_check=True))
        rec["raw_graph"]=rec["raw_native"] and s["components"]==1 and s["periodic_rank"]==3 and len(s["used_nodes"])==len(g.symbols) and s["duplicate_edges"]==0
        rec["canonical_graph"]=bool(decoder.check_SLICES(text, strategy=4,dupli_check=False))
        if rec["canonical_graph"]:
            rec["canonical"]=decoder.get_canonical_SLICES(text,strategy=4)
    except Exception as exc:
        rec["error"]=f"{type(exc).__name__}: {exc}"
    prev=meta[rec["id"]]
    rec["historical_decode_status"]=prev["decode_status"]
    rec["historical_relax_converged"]=prev.get("relax_converged")
    results.append(rec)
    metrics["total"]+=1
    for k in ("syntax","raw_graph","canonical_graph"):
        metrics[k]+=bool(rec[k])
    if "duplicate_edges" in rec:
        metrics["syntax_with_duplicate"]+=rec["duplicate_edges"]>0
        metrics["periodic_rank_"+str(rec["periodic_rank"])]+=1
        metrics["components_"+str(rec["components"])]+=1
        metrics["all_nodes_covered"]+=rec["node_coverage"]==1
    metrics["historical_"+str(rec["historical_decode_status"])]+=1
with (root/"pgcd/results/historical_raw_metrics.jsonl").open("x") as out:
    for row in results:
        out.write(json.dumps(row)+"\n")
with (root/"pgcd/results/historical_raw_summary.json").open("x") as out:
    json.dump(metrics,out,indent=2)
