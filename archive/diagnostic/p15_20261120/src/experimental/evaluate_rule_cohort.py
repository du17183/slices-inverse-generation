"""P1.5 unified request-denominator audit, structure scores and paired bootstrap."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from pymatgen.core import Composition,Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES

from periodic_graph_equivalence import equivalent
from periodic_graph_validator import Graph,graph_state,parse_text,validate
from prefix_state_machine import PrefixState,TokenSchema


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rows(a):
    requested=read_jsonl(a.out/"generation/rule_constrained_generation.jsonl")
    assert Counter(r["arm"] for r in requested)=={"M0":200,"M1":200}
    return sorted(requested,key=lambda r:r["candidate_id"])


def crystal_system(sg):
    if sg is None:
        return None
    for bound,name in ((2,"triclinic"),(15,"monoclinic"),(74,"orthorhombic"),
                       (142,"tetragonal"),(167,"trigonal"),(194,"hexagonal"),(230,"cubic")):
        if sg<=bound:
            return name
    raise ValueError(f"invalid space group {sg}")


def rule_failure(r,schema,tokens):
    state=PrefixState(schema)
    for step,i in enumerate(r["token_ids"]):
        token=tokens[i]
        if token not in state.allowed(415-step):
            r.update(rule_failure_step=step,rule_failure_phase=state.phase)
            break
        state.accept(token)
    info=graph_state(state.node_types,state.edges) if state.node_types else {}
    r.update(rule_nodes=len(state.node_types),rule_nodes_covered=len(state.used_nodes),
             rule_graph_components=info.get("components"),rule_graph_periodic_rank=info.get("periodic_rank"),
             rule_graph_lattice_index=info.get("lattice_index"))


def prepare(a):
    parser=SLICES(relax_model="none")
    records=rows(a)
    vocabulary=json.loads(a.split.read_text())["vocab"]
    schema=TokenSchema(vocabulary)
    for r in records:
        s=r["SLICES"]
        r.update(grammar_valid=False,native_parse_valid=False,audited_graph_valid=False)
        if r["status"] in ("RULE_DEAD_END","BUDGET_INCOMPLETE"):
            rule_failure(r,schema,vocabulary)
        try:
            graph=parse_text(s)
            r["grammar_valid"]=True
            r["raw_composition"]=Composition(Counter(graph.symbols)).reduced_formula
            r["prefix_system"]=crystal_system(graph.space_group)
            r["prefix_matches_system"]=r["prefix_system"]==r["crystal_system"]
            r.update(validate(graph))
        except (ValueError,IndexError,KeyError) as exc:
            r["graph_error"]=str(exc)
        try:
            parser.from_SLICES(s,4,fix_duplicate_edge=False)
            r["native_parse_valid"]=True
        except Exception as exc:
            r["native_parse_error"]=str(exc)
        r["native_gate"]=bool(parser.check_SLICES(s,4,dupli_check=False,graph_rank_check=True))
        r["decode_eligible"]=r["native_gate"] and r["status"] not in ("RULE_DEAD_END","BUDGET_INCOMPLETE")
    with (a.out/"generation_graph_audit.json").open("x") as f:
        json.dump(records,f,allow_nan=False)
    original=json.loads((a.parent/"upstream/MatterGPT/0_dataset/cifs_filtered.json").read_text())
    groups=json.loads(a.split.read_text())["groups"]
    with (a.out/"train_structure_references.json").open("x") as f:
        json.dump([original[r["representative"]] for r in groups if r["split"]=="train"],f)


def paired_ci(arms,key):
    base=[float(np.mean([r[key] for r in arms[m]["group"][i]])) for m in ("M0","M1") for i in range(10)]
    dif=(np.array(base[10:])-base[:10]).reshape(5,2)
    rng=np.random.default_rng(16093015)
    indices=rng.integers(0,2,size=(20000,5,2))
    draws=np.take_along_axis(dif[None,:,:],indices,axis=2).mean(axis=(1,2))
    return [float(dif.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def compare(a):
    generated={r["candidate_id"]:r for r in json.loads((a.out/"generation_graph_audit.json").read_text())}
    decoded={r["candidate_id"]:r for r in read_jsonl(a.out/"decode/decode_progress.jsonl")}
    arms=defaultdict(lambda:{"rows":[],"group":defaultdict(list)})
    for cid,r in generated.items():
        d=decoded[cid]
        r.update(decode_status=d["decode_status"],decode_success=d["decode_status"]=="FULL_STRUCTURE_RETURNED",
                 decode_seconds=d.get("wall_seconds",0.0))
        r["geometric_system_match"]=bool(r["decode_success"] and d.get("reconstructed_system")==r["crystal_system"])
        r["completed_generation"]=r["status"] not in ("BUDGET_INCOMPLETE","RULE_DEAD_END")
        if r["decode_success"]:
            try:
                source=parse_text(r["SLICES"])
                structure=Structure.from_file(d["structures"][-1])
                r["reconstructed_composition"]=structure.composition.reduced_formula
                after=Graph([s.specie.symbol for s in structure],[(i,j,(x,y,z)) for i,j,x,y,z,_ in d["reconstructed_edges"]])
                r["invariant_topology"]=equivalent(source,after)
                for v in (.001,.01,.05,.1):
                    r[f"system_match_{v}"]=SpacegroupAnalyzer(structure,symprec=v).get_crystal_system()==r["crystal_system"]
            except Exception as exc:
                r["topology_error"]=f"{type(exc).__name__}: {exc}"
        arms[r["arm"]]["rows"].append(r)
        arms[r["arm"]]["group"][r["group"]].append(r)
    keys=("completed_generation","grammar_valid","native_parse_valid","native_gate",
          "audited_graph_valid","decode_success","geometric_system_match")
    summary={"paired":{"M1-M0":{key:paired_ci(arms,key) for key in keys}},
             "joint_decode_wall_seconds":json.loads((a.out/"decode/run_summary.json").read_text())["wall_seconds"]}
    for arm,bucket in arms.items():
        rs=bucket["rows"]
        ok=[r for r in rs if r["decode_success"]]
        graphs=[r for r in rs if r.get("index_valid")]
        d={key:sum(bool(r[key]) for r in rs) for key in keys}
        compositions=Counter(r["reconstructed_composition"] for r in ok if "reconstructed_composition" in r)
        d.update(n=len(rs),prefix_system_known=sum(r.get("prefix_system") is not None for r in rs),
                 prefix_system_match=sum(r.get("prefix_matches_system",False) for r in rs), decoder_pass_count_given_gate=len(ok),decode_given_gate_denominator=sum(r["decode_eligible"] for r in rs),
                 covered=sum(r["node_coverage_valid"] for r in graphs),
                 rank3=sum(r["periodic_rank_valid"] for r in graphs),n_assessable_graph=len(graphs),
                 duplicate_rows=sum(not r["duplicate_edge_valid"] for r in graphs),
                 n_compositions=len(compositions), composition_counts=compositions,
                 raw_composition_counts=Counter(r["raw_composition"] for r in rs if "raw_composition" in r),
                 topology=Counter(r.get("invariant_topology","INCONCLUSIVE") for r in ok),
                 end_reason=Counter(r["status"] for r in rs),
                 sensitivity={str(v):sum(bool(r.get(f"system_match_{v}")) for r in rs) for v in (.001,.01,.05,.1)},
                 generation_request_mean_s=float(np.mean([r["time_per_request_s"] for r in rs])),
                 pipeline_cpu_worker_seconds=sum(r["time_per_request_s"]+r["decode_seconds"] for r in rs))
        summary[arm]=d
    with (a.out/"unified_metrics.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
    result_rows=list(generated.values())
    cols=list(dict.fromkeys(k for r in result_rows for k in r if k!="token_ids"))
    with (a.out/"unified_metrics.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,cols,extrasaction="ignore")
        w.writeheader();w.writerows(result_rows)
    for arm in ("M0","M1"):
        with (a.out/f"decode_for_novelty_{arm}.jsonl").open("x") as f:
            for cid,d in decoded.items():
                if cid.startswith(arm+"-"):
                    f.write(json.dumps(d)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","compare"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--parent",type=Path,required=True)
    ap.add_argument("--split",type=Path,required=True)
    args=ap.parse_args()
    (prepare if args.phase=="prepare" else compare)(args)
