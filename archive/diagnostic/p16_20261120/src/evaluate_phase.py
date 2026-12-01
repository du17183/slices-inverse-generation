"""Build identical admitted decoder inputs and analyze full-request paired outcomes."""
import argparse
import csv
import hashlib
import json
import sys
import warnings
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator,StructureMatcher
from pymatgen.core import Composition,Structure
from slices.core import SLICES
from slices.tobascco_net import Net

from periodic_graph_validator import parse_text,validate

ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent


def write_csv(rows,path):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def raw_rows(phase):
    folders=[ROOT/"results/p16/B_samples"] if phase=="B" else sorted((ROOT/"results/p16/C_samples").glob("seed_*"))
    records=[json.loads(l) for p in folders for l in (p/"sample_progress.jsonl").read_text().splitlines()]
    assert len(records)==(4000 if phase=="B" else 1200)
    return records


def prepare(phase,out):
    rows=raw_rows(phase)
    native = Net.require_lattice_basis
    parser=SLICES(relax_model="none")
    texts={}
    jobs={}
    for r in rows:
        text=r["SLICES"]
        if text not in texts:
            ev={}
            try:
                g=parse_text(text)
                ev.update(grammar=True,formula=Composition(Counter(g.symbols)).reduced_formula)
                v=validate(g)
                for name in ("index_valid","node_coverage_valid","audited_graph_valid","periodic_rank_valid",
                             "duplicate_edge_valid","lattice_index"):
                    if name in v: ev[name]=v[name]
            except (ValueError,IndexError,KeyError) as exc:
                ev.update(grammar=False,grammar_error=str(exc))
            try:
                Net.require_lattice_basis=Net.get_lattice_basis
                ev["official_graph_valid"]=bool(parser.check_SLICES(text,4))
            finally:
                Net.require_lattice_basis=native
            ev["patched_graph_valid"]=bool(parser.check_SLICES(text,4)) if ev["official_graph_valid"] else False
            texts[text]=ev
        r.update(texts[text])
        r["completed_generation"]=r["status"] not in ("RULE_DEAD_END","BUDGET_INCOMPLETE")
        r["decode_eligible"]=r["completed_generation"] and r["patched_graph_valid"]
        did=hashlib.sha256(text.encode()).hexdigest()[:20]
        r["decode_id"]=did if r["decode_eligible"] else None
        if r["decode_eligible"]:
            jobs.setdefault(did,dict(candidate_id=did,decode_eligible=True,SLICES=text))
            assert jobs[did]["SLICES"]==text
    print("raw requests",len(rows),"unique literals",len(texts),"unique decoded",len(jobs),flush=True)
    (out/"annotated.json").write_text(json.dumps(rows,allow_nan=False))
    (out/"decode_jobs.json").write_text(json.dumps(list(jobs.values())))


def intervals(rows,arm0,arm1,fields):
    grouped=defaultdict(dict)
    for r in rows:
        grouped[(r["train_seed"],r["arm"],r["group"])][r["pair_id"]]=r
    seeds=sorted({r["train_seed"] for r in rows})
    rng=np.random.default_rng(16096123)
    out=[]
    for field in fields:
        diffs=[]
        for t in seeds:
            d=[]
            for k in range(10):
                a,b=[grouped[t,arm,k] for arm in (arm0,arm1)]
                assert a.keys()==b.keys()
                assert all((a[i]["sampling_seed"],a[i]["crystal_system"],a[i]["target_eform"],a[i]["target_bandgap"])==
                           (b[i]["sampling_seed"],b[i]["crystal_system"],b[i]["target_eform"],b[i]["target_bandgap"]) for i in a)
                d.append(np.mean([int(b[i].get(field,False))-int(a[i].get(field,False)) for i in a]))
            arr=np.array(d).reshape(5,2); diffs.append(arr)
            j=rng.integers(0,2,size=(20000,5,2))
            sampled=np.take_along_axis(arr[None,:,:],j,axis=2).mean(axis=(1,2))
            lo,hi=np.quantile(sampled,[.025,.975])
            out.append(dict(train_seed=t,metric=field,contrast=f"{arm1}-{arm0}",
                            effect_pp=float(arr.mean()*100),lo_pp=float(lo*100),hi_pp=float(hi*100),unit="condition-stratified paired batches"))
        ds=np.stack(diffs)
        if len(ds)>1:
            seedidx=rng.integers(0,len(ds),size=(20000,len(ds)))
            batch=rng.integers(0,2,size=(20000,len(ds),5,2))
            sampled=np.take_along_axis(ds[seedidx],batch,axis=3).mean(axis=(1,2,3))
            lo,hi=np.quantile(sampled,[.025,.975])
            out.append(dict(train_seed="pooled",metric=field,contrast=f"{arm1}-{arm0}",
                            effect_pp=float(ds.mean()*100),lo_pp=float(lo*100),hi_pp=float(hi*100),
                            unit="hierarchical training seeds then paired batches",between_seed_SD_pp=float(np.std(ds.mean(axis=(1,2)),ddof=1)*100)))
    return out


def compare(phase,out):
    rows=json.loads((out/"annotated.json").read_text())
    dec={z["candidate_id"]:z for z in (json.loads(l) for l in (out/"decode/decode_progress.jsonl").read_text().splitlines())}
    assert not any(r["decode_status"]=="WORKER_ERROR" for r in dec.values())
    source=json.loads((P/"upstream/MatterGPT/0_dataset/cifs_filtered.json").read_text())
    manifest=json.loads((P/"p15_20261120/configs/split_manifest_v2.json").read_text())
    by_formula=defaultdict(list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in (x["representative"] for x in manifest["groups"] if x["split"]=="train"):
            s=Structure.from_str(source[i]["cif"],fmt="cif")
            by_formula[s.composition.element_composition.reduced_formula].append((i,s))
    matcher=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,
                             attempt_supercell=False,comparator=ElementComparator())
    for r in rows:
        d=dec.get(r["decode_id"])
        r["decode_status"]=d["decode_status"] if d else "GATE_OR_BUDGET_REJECTED"
        r["full_structure"]=r["decode_status"]=="FULL_STRUCTURE_RETURNED"
        if d:
            r["decoder_seconds"]=d.get("wall_seconds")
            r["decoder_failure_stage"]=d.get("failure_stage")
            r["structure_path"]=d.get("structures",[])[-1] if d.get("structures") else None
    groups=defaultdict(list)
    for r in rows:
        groups[r["train_seed"],r["arm"]].append(r)
    structures={}
    novelty={}
    paircache={}
    summaries=[]
    flags=("completed_generation","grammar","node_coverage_valid","periodic_rank_valid","official_graph_valid",
           "patched_graph_valid","audited_graph_valid","full_structure")
    for (seed,arm),rr in sorted(groups.items()):
        peers=defaultdict(list)
        comp=Counter()
        for r in rr:
            if not r["full_structure"]:
                continue
            key=r["decode_id"]
            if key not in structures:
                structures[key]=Structure.from_file(r["structure_path"])
            s=structures[key]
            name=s.composition.element_composition.reduced_formula
            comp[name]+=1
            if key not in novelty:
                novelty[key]=not any(matcher.fit(s,t) for _,t in by_formula[name])
            r["novel_to_train"]=novelty[key]
            tie=None
            for j in peers[name]:
                pair=tuple(sorted((key,j)))
                if pair not in paircache:
                    paircache[pair]=key==j or bool(matcher.fit(s,structures[j]))
                if paircache[pair]:
                    tie=j
                    break
            r["unique_structure"]=tie is None
            if tie is None:
                peers[name].append(key)
        d=dict(train_seed=seed,arm=arm,n=len(rr))
        for col in flags:
            d[col]=sum(bool(r.get(col,False)) for r in rr)
        d["decode_eligible"]=sum(r["decode_eligible"] for r in rr)
        d["duplicate_edges"]=sum(r.get("duplicate_edge_valid") is False for r in rr)
        d["budget_failure"]=sum(not r["completed_generation"] for r in rr)
        for field in ("unique_structure","novel_to_train"):
            d[field]=sum(bool(r.get(field,False)) for r in rr)
        d["novel_unique"]=sum(bool(r.get("unique_structure",False) and r.get("novel_to_train",False)) for r in rr)
        d["unique_compositions"]=len(comp)
        freq=np.array(list(comp.values()),float)
        if len(freq):
            probs=freq/freq.sum()
            d["shannon_composition_bits"]=float(-np.sum(probs*np.log2(probs)))
        d.update(mean_tokens=float(np.mean([r["sampled_tokens"] for r in rr])),
                 mean_gen_seconds=float(np.mean([r["amortized_seconds"] for r in rr])),
                 decode_calls_unique=len({r["decode_id"] for r in rr if r["decode_id"]}),
                 physical_forward_calls=sum({r["group"]:r["batch_forward_calls"] for r in rr}.values()) if arm!="EOS" else 0)
        summaries.append(d)
    compared=[("Base","Reserve"),("Base","EOS"),("Reserve","Extended")] if phase=="B" else [("M0","Base")]
    stat=[r for a,b in compared for r in intervals(rows,a,b,("audited_graph_valid","full_structure","node_coverage_valid"))]
    suffix="budget_ablation.csv" if phase=="B" else "multiseed_generation.csv"
    write_csv(summaries,ROOT/"results/p16"/suffix)
    write_csv(stat,out/"paired_statistics.csv")
    full=[{k:v for k,v in r.items() if k!="token_ids"} for r in rows]
    write_csv(full,out/"request_outcomes.csv")
    print(json.dumps(summaries,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("prepare","compare"))
    ap.add_argument("--phase",choices=("B","C"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.action=="prepare":
        a.out.mkdir()
    (prepare if a.action=="prepare" else compare)(a.phase,a.out)
