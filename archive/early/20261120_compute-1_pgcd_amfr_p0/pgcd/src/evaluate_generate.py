"""Evaluate all requests from a formal PGCD arm, preserving raw and repaired eligibility."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import traceback

from periodic_graph_validator import graph_state, parse_text
from slices.core import SLICES
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

sys.path.append(str(Path(os.environ["BANK"])/"scripts"))
from decode_candidates import initialize, reconstruct

OUT = None
PARSER = None


def init(out):
    global OUT, PARSER
    OUT = out
    initialize(out, "nequip-l")
    PARSER = SLICES(relax_model="none")


def evaluate(record):
    row = {"id":record["id"],"seed":record["seed"],"arm":record["arm"],
           "generation_time":record["wall_s_per_request"],"post_first_pad_content":record["post_first_pad_content"],
           "tokens":record["content_token_count"],"generation_status":record["status"],
           "stage1_returned":False,"stage2_returned":False,"stage3_returned":False,
           "syntax":False,"raw_graph":False,"canonical_graph":False,
           "qualified":False,"converged":False}
    begin = time.perf_counter()
    text = record["SLICES_to_first_pad"]
    try:
        if record["status"] != "GENERATED":
            row["error"] = record["error"]
            return row
        graph = parse_text(text)
        stats = graph_state(graph.symbols,graph.edges)
        row.update(syntax=True, components=stats["components"],rank=stats["periodic_rank"],
                   n_edges=len(graph.edges),duplicates=stats["duplicate_edges"],
                   node_coverage=len(stats["used_nodes"])/len(graph.symbols))
        row["raw_graph"] = (row["node_coverage"]==1 and row["components"]==1 and row["rank"]==3 and
                            row["duplicates"]==0 and bool(PARSER.check_SLICES(text,strategy=4,dupli_check=True)))
        row["native_accepted_after_repair"] = bool(PARSER.check_SLICES(text,strategy=4,dupli_check=False))
        if not row["native_accepted_after_repair"]:
            return row
        canonical = PARSER.get_canonical_SLICES(text,strategy=4)
        row["canonical"] = canonical
        row["canonical_graph"] = bool(PARSER.check_SLICES(canonical,strategy=4,dupli_check=False))
        if not row["canonical_graph"]:
            return row
        decoded = reconstruct({"candidate_id":row["id"],"SLICES":canonical,"decode_eligible":True}, OUT)
        stages = int(decoded.get("stages_returned",0))
        row.update(stage1_returned=stages>=1,stage2_returned=stages>=2,stage3_returned=stages==3,
                   converged=decoded.get("relax_converged") is True,decode=decoded)
        row["qualified"] = (row["stage3_returned"] and row["converged"] and
                            decoded.get("decode_status")=="FULL_STRUCTURE_RETURNED" and
                            decoded["volume_per_atom"]>=2 and decoded["shortest_periodic_distance"]>=.5 and
                            not decoded["abnormal_lattice"])
    except Exception:
        row["error"] = traceback.format_exc()
    finally:
        row["evaluation_time"] = time.perf_counter()-begin
    return row


def structure_metrics(rows, reference):
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    refs={}
    for r in json.loads(reference.read_text()):
        s=Structure.from_str(r["cif"],fmt="cif")
        refs.setdefault(s.composition.reduced_formula,[]).append(s)
    seen={}
    for row in rows:
        if row["qualified"]:
            try:
                s=Structure.from_file(row["decode"]["structures"][-1])
                f=s.composition.reduced_formula
                peers=seen.setdefault(f,[])
                row["unique"] = not any(matcher.fit(s,t) for t in peers)
                if row["unique"]:
                    peers.append(s)
                row["novel_bundled"] = not any(matcher.fit(s,t) for t in refs.get(f,[]))
                row["formula"] = f
            except Exception:
                row["structure_match_error"] = traceback.format_exc()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--candidates",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=6)
    args=cli.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("SLICES_DEVICE")!="cpu":
        cli.error("require CUDA hidden and native NequIP CPU")
    work=args.out.resolve()
    work.mkdir()
    for directory in ("worker_logs","structures","workers"):
        (work/directory).mkdir()
    raw=list(map(json.loads,args.candidates.open()))
    if len(raw)!=len({r["id"] for r in raw}) or len({r["arm"] for r in raw})!=1:
        raise ValueError("candidate IDs must be unique within exactly one arm")
    start=time.perf_counter()
    rows=[]
    with (work/"native_progress.jsonl").open("x") as f, ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(work,)) as pool:
        for row in pool.map(evaluate,raw):
            rows.append(row)
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
    structure_metrics(rows,Path(os.environ["UPSTREAM"])/"MatterGPT/0_dataset/cifs_filtered.json")
    with (work/"evaluated.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False)+"\n")
    measures={}
    keys=("syntax","raw_graph","canonical_graph","stage1_returned","stage2_returned","stage3_returned",
          "converged","qualified","unique","novel_bundled")
    for seed in sorted({r["seed"] for r in rows}):
        matched=[r for r in rows if r["seed"]==seed]
        measures[seed]=dict(n=len(matched),**{k:sum(r.get(k,False) for r in matched) for k in keys})
        formulas=Counter(r.get("formula") for r in matched if r.get("formula"))
        measures[seed].update(comp_unique=len(formulas),generation_seconds=sum(r["generation_time"] for r in matched),
                              eval_worker_seconds=sum(r["evaluation_time"] for r in matched))
    with (work/"per_seed.json").open("x") as f:
        json.dump(dict(seeds=measures,evaluation_wall=time.perf_counter()-start),f,indent=2)


if __name__=="__main__":
    main()
