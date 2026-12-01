"""Build only reproducible, leakage-checked C2 structure preferences."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import math
import os
from pathlib import Path
import random
import re
import time

import networkx as nx
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition,Structure
from slices.core import SLICES

from io31 import DATA,D,EXP,HERE,P16,P26,P28,ROOT,STOI,archive_member,condition_key,csv_out,decode_completion,digest,dump,endpoint,read,rows,seed
from constraints import Grammar, State

P=D["preference_audit"]
CPU_WORKERS=16
_POOL=None


def add(out,file,label,archive=None):
    sha=archive_member(archive,file) if archive is not None else digest(file)
    for old in read(file):
        r=dict(old)
        body,first,status=decode_completion(r["token_ids"])
        # Retain historical evaluation only when it was of precisely this body.
        same=body is not None and body==r.get("slices")
        r.update(preference_id=f"{label}|{r.get('sample_id',r['candidate_id'])}",
                 audited_source=label,source_file=str(file.relative_to(ROOT)),source_sha=sha,
                 body=body,readout_latest=status,first_eos_latest=first,body_identity=same)
        if label=="P14":
            r["preference_id"]=f"P14|{file.parents[1].name}:{r['candidate_id']}"
            r["arm"]="C0"
            r["task"]=file.parents[1].name.split("_")[1]
            r["train_seed"]=int(file.parents[1].name.split("seed")[-1])
        if "task" not in r:
            r["task"]="eform" if set(r["condition"])=={"formation_energy_per_atom"} else "other"
        if "evidence_dir" not in r:
            r["evidence_dir"]=str(file.parent)
        weight=r.get("weight_sha") or r.get("checkpoint_sha") or r.get("checkpoint_sha256")
        r["pref_weight"]=weight
        r["raw_condition_key"]=condition_key(r)
        out.append(r)


def all_sources():
    from io31 import A30,B30
    data=[]
    for p in sorted((EXP).glob("baseline_*/evaluation/outcomes.json")):
        add(data,p,"P14")
    for p in sorted(P16.glob("runs/*/C2/evaluation/outcomes.json")):
        add(data,p,"P16",P16)
    add(data,P28/"p27_readout_reaudit/all_outcomes.json","P27@P28",P28)
    add(data,P28/"data/fudge_gpu/outcomes.json","P28-FUDGE",P28)
    for p in sorted(A30.glob("runs/*/outcomes.json")):
        add(data,p,"P30-A",A30)
    for p in sorted(B30.glob("curriculum/runs/*/*/evaluation/outcomes.json")):
        add(data,p,"P30-B",B30)
    assert len({r["preference_id"] for r in data})==len(data)
    return data


def rank_detail(dec):
    """Independent quotient-graph and voltage-cycle witnesses; no GFN computation."""
    symbols=list(dec.atom_symbols)
    n=len(symbols)
    edges=[tuple(map(int,e)) for e in dec.edge_indices]
    volt=np.asarray(dec.to_jimages,dtype=int)
    if any(not (0<=u<n and 0<=v<n) for u,v in edges):
        return dict(cause="UNADDRESSABLE",rank=None)
    g=nx.MultiGraph()
    g.add_nodes_from(range(n))
    for j,(u,v) in enumerate(edges):
        g.add_edge(u,v,key=j)
    connected=nx.number_connected_components(g)
    axes=np.any(volt!=0,axis=0) if len(edges) else np.zeros(3,dtype=bool)
    ii=[set(np.flatnonzero(volt[:,j])) for j in range(3)] if len(edges) else [set(),set(),set()]
    first,second,last=ii
    a,b=(first,second) if len(second)>=len(first) else (second,first)
    ab=first | second
    cut=(ab-last) if len(first)+len(second)>=len(last) else (last-ab)
    potentials={}
    path_mst=nx.Graph()
    path_mst.add_nodes_from(g)
    for u,v,k in nx.minimum_spanning_edges(g,keys=True,data=False):
        if u==v:
            continue
        d=volt[k]
        start,stop=edges[k]
        path_mst.add_edge(start,stop,step=d,origin=start)
    for root in g.nodes:
        if root in potentials:
            continue
        potentials[root]=np.zeros(3,dtype=int)
        for u,v in nx.bfs_edges(path_mst,root):
            ctx=path_mst[u][v]
            delta=ctx["step"] if ctx["origin"]==u else -ctx["step"]
            potentials[v]=potentials[u]+delta
    loops=[potentials[u]+volt[j]-potentials[v] for j,(u,v) in enumerate(edges)]
    periodic=int(np.linalg.matrix_rank(np.array(loops,dtype=float))) if loops else 0
    rank=len(edges)-n+connected
    coverage=len({i for pair in edges for i in pair})
    cause="UNKNOWN"
    if rank<3:
        cause="HOMOLOGY_RANK_LT3"
    elif coverage!=n:
        cause="UNCOVERED_NODE"
    elif not axes.all():
        cause="TRANSLATION_AXIS_ABSENT"
    elif not (b-a) or not cut:
        cause="NATIVE_AXIS_SUPPORT_CHECK"
    elif periodic<3:
        cause="VOLTAGE_CYCLE_RANK_LT3"
    return dict(cause=cause,n=n,edges=len(edges),components=connected,rank=rank,voltage_rank=periodic)


def load_worker(scratch):
    global _POOL
    import sys
    root=ROOT/"repositories/SLICES-v4.0.2/src"
    sys.path.insert(0,str(root))
    from structure_eval import init,calculate,mkdir_output
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    init(scratch)
    _POOL=(calculate,mkdir_output)


def replay(task):
    r,witness=task
    kind=r["status"]
    attempts=[]
    for j in range(2):
        gen_seed=seed(r["preference_id"],"reconstruction_replay",j)%1_000_000_000
        destination=HERE/"runtime/preference_replay_endpoints"/f"{seed(r['preference_id']):016x}_{j}"
        calc,mkdir_output=_POOL
        mkdir_output(destination)
        use={k:r[k] for k in ("candidate_id","condition","target_system","sample_id","dead_step")}
        use.update(slices=r["body"],rng_seed=gen_seed,decode_this=True,evidence_dir=str(destination))
        result=calc((str(destination),use))
        attempts.append(dict(status=result["status"],reasonable=result["reasonable"],
            error=result.get("error"),traceback=result.get("traceback"),rng=gen_seed,
            wall_s=result.get("wall_s"),vol=result.get("volume_per_atom_A3"),full=result["full_reconstruction"]))
    exact_failure=(all((a["status"],a["reasonable"])==(kind,False) for a in attempts))
    if kind=="RECONSTRUCTION_FAIL":
        exact_failure &= all(a["error"]==r.get("error") for a in attempts)
    return dict(id=r["preference_id"],success=bool(exact_failure),witness=witness,original=kind,
                original_error=r.get("error"),attempts=attempts)


def candidate(row,g,parser):
    if row["arm"]!="C2":
        return "NOT_C2",None
    if not row["body_identity"] or row["readout_latest"]!="OK":
        return "OLD_OR_MISSING_EOS",None
    if (row["task"]!="eform" or row["condition"]!={"formation_energy_per_atom":P["target"]}
            or not row["pref_weight"] or not row.get("parse_ok")
            or row.get("dead_step") is not None or row["audited_source"]=="P28-FUDGE"):
        return "OUT_OF_FORMATION_M1_PILOT_CONTRACT",None
    state=State(g)
    for token in row["body"].split():
        state.append(token)
    if not state.ready(2):
        return "PREFIX_DOES_NOT_CERTIFY_C2",None
    try:
        parser.from_SLICES(row["body"],strategy=4,fix_duplicate_edge=True)
        formula=Composition(Counter(parser.atom_symbols)).reduced_formula
        detail=rank_detail(parser)
    except (ValueError,IndexError,RuntimeError) as e:
        return "QUARANTINE_PARSE",dict(error=repr(e))
    detail["formula"]=formula
    if row["reasonable"] and row["full_reconstruction"]:
        return "WINNER_ELIGIBLE",detail
    if row["status"]=="NATIVE_GRAPH_REJECTED" and detail["cause"]!="UNKNOWN":
        return "NEGATIVE_REPLAY",detail
    if row["status"]=="FULL_ENDPOINT" and row["full_reconstruction"] and not row["reasonable"]:
        return "NEGATIVE_REPLAY",dict(detail,cause="FROZEN_REASONABLE_GUARD")
    if row["status"]=="RECONSTRUCTION_FAIL" and row.get("traceback"):
        # Fixed SLI2Cry periodic basis construction, exclude inferred GFN/MLIP/solver errors.
        basis_shape=re.search(r"ValueError\('shapes \(\d+,\d+\) and \(\d+,3\) not aligned",row.get("error") or "")
        scope="self.cycle_cocycle_I, self.periodic_rep" in row["traceback"]
        lattice="self.lattice_basis, self.eon_projection" in row["traceback"]
        if basis_shape and scope:
            return "NEGATIVE_REPLAY",dict(detail,cause="SLI2CRY_PERIODIC_BASIS_SHAPE")
        if lattice and detail.get("voltage_rank",3)<3:
            return "NEGATIVE_REPLAY",dict(detail,cause="VOLTAGE_CYCLE_RANK_LT3_WITH_BASIS_FAILURE")
    return "QUARANTINE_UNRESOLVED_FAILURE",detail


def heldout_table(keys):
    bank=defaultdict(list)
    for r in rows(P26/"reports/P26_dataset_A_manifest.csv"):
        if r["Split"] in ("val","test") and r["Composition"] in keys:
            s=Structure.from_str(r["CIF"],fmt="cif")
            assert s.composition.reduced_formula==r["Composition"]
            bank[r["Composition"]].append((r["Group_ID"],r["Split"],s))
    return bank


def structure_clear(row,witness,holdout,matcher):
    formula=witness["formula"]
    candidates=holdout[formula]
    if row["full_reconstruction"]:
        obj=Structure.from_dict(read(endpoint(row)))
        if obj.composition.element_composition.reduced_formula!=formula:
            return "QUARANTINE_FORMULA_INCONSISTENT",[],None
        found=[f"{split}:{gid}" for gid,split,s in candidates
               if matcher.fit(obj,s) and matcher.fit(s,obj)]
        return ("QUARANTINE_HELDOUT_MATCH" if found else "CLEAR_3D",found,obj)
    if candidates:
        return "QUARANTINE_NO_3D_SHARED_COMPOSITION",[(split,gid) for gid,split,_ in candidates],None
    # Exact species + primitive cell matching requires the reduced composition to agree.
    return "CLEAR_HELDOUT_FORMULA_DISJOINT",[],None


def failure_status(r):
    if r["status"].startswith("SYNTAX"):
        return "Syntax Failure"
    if r["status"].startswith("PARSER"):
        return "Parse Failure"
    if r["status"]=="NATIVE_GRAPH_REJECTED":
        return "Periodic Graph Failure"
    if r["status"] in ("RECONSTRUCTION_FAIL","NO_REFINED_ENDPOINT"):
        return "Reconstruction Failure"
    if r["full_reconstruction"] and not r["reasonable"]:
        return "Reasonableness Failure"
    if r["reasonable"]:
        return "Reasonable"
    return "Ambiguous Failure"


def census(all_):
    groups=defaultdict(list)
    counts=[]
    for r in all_:
        key=(r["audited_source"],r["arm"],r["task"],r.get("train_seed"),
             r.get("pref_weight"),r["raw_condition_key"])
        groups[key].append(r)
    for key,rr in sorted(groups.items(),key=lambda q:str(q[0])):
        held=[r for r in rr if r["body_identity"]]
        counts.append(dict(source=key[0],decoder=key[1],task=key[2],seed=key[3],checkpoint=key[4],condition=key[5],
              requests=len(rr),aligned_eos_endpoints=len(held),excluded=len(rr)-len(held),
              parsed=sum(r["parse_ok"] for r in held),built=sum(r["full_reconstruction"] for r in held),
              reasonable=sum(r["reasonable"] for r in held),failures=dict(Counter(map(failure_status,held)))))
    csv_out(DATA/"history_census.csv",counts)


def align_pairs(cases):
    pools=defaultdict(list)
    for r,w,label in cases:
        k=(r["audited_source"],r["pref_weight"],r.get("model_arm"),r["raw_condition_key"])
        pools[k].append((r,w,label))
    graph=nx.Graph()
    defs={}
    for k,group in sorted(pools.items(),key=lambda a:str(a[0])):
        pos=[(r,v) for r,v,l in group if l=="winner"]
        neg=[(r,v) for r,v,l in group if l=="loser"]
        for win,a in pos:
            for los,b in neg:
                x,y=a["formula"],b["formula"]
                gap=abs(win["first_eos_latest"]-los["first_eos_latest"])
                if x==y or gap>P["max_length_span_tokens"]:
                    continue
                key=tuple(sorted((x,y)))
                # Absolute closeness control + deterministic tie break.
                token_tie=seed(win["preference_id"],los["preference_id"])%1000
                cost=-(gap*1000+token_tie)
                if key not in defs or cost>defs[key][0]:
                    defs[key]=(cost,win,a,los,b)
    for (x,y),(cost,*rest) in defs.items():
        graph.add_edge(x,y,weight=cost)
    pairs=[]
    for x,y in sorted(tuple(sorted(v)) for v in nx.max_weight_matching(graph,maxcardinality=True)):
        cost,u,a,v,b=defs[x,y]
        pid=f"pair:{seed(u['preference_id'],v['preference_id']):016x}"
        pair=dict(pair_id=pid,source=u["audited_source"],checkpoint=u["pref_weight"],
                  winner_id=u["preference_id"],loser_id=v["preference_id"],system=u["target_system"],
                  winner_formula=a["formula"],loser_formula=b["formula"],
                  winner_length=u["first_eos_latest"]+1,loser_length=v["first_eos_latest"]+1,
                  winner_rng=u["rng_seed"],loser_rng=v["rng_seed"],failure=b["cause"],
                  train_seed=u.get("train_seed"),condition=u["condition"],
                  winner=list(u["token_ids"][:u["first_eos_latest"]+1]),
                  loser=list(v["token_ids"][:v["first_eos_latest"]+1]))
        pairs.append(pair)
    # No composition appears in two pairs. A pair is one indivisible component.
    assert len({c for r in pairs for c in (r["winner_formula"],r["loser_formula"])})==2*len(pairs)
    by=defaultdict(list)
    for r in pairs:
        by[r["system"]].append(r)
    for k,rr in by.items():
        n=round(len(rr)*P["holdout_by_structural_group"])
        for i,r in enumerate(sorted(rr,key=lambda a:seed(a["pair_id"],"val_split"))):
            r["split"]="val" if i<n else "train"
    return pairs


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    t=time.monotonic()
    all_=all_sources()
    census(all_)
    decoder=SLICES(relax_model="none")
    g=Grammar(STOI)
    pending=[]
    supported=[]
    audit=[]
    for r in all_:
        if r["arm"]!="C2":
            continue
        label,w=candidate(r,g,decoder)
        evidence=dict(id=r["preference_id"],cohort=r["audited_source"],seed=r.get("train_seed"),
                      model=r["pref_weight"],system=r["target_system"],condition=r["condition"],
                      ref_length=r["first_eos_latest"],frozen_failure=failure_status(r),
                      frozen_status=r["status"],same_first_eos=r["body_identity"],candidate_stage=label,
                      reason=w.get("cause") if w else None,admission=label,heldout_matches=None)
        audit.append(evidence)
        if label in ("NEGATIVE_REPLAY","WINNER_ELIGIBLE"):
            supported.append((r,w,label,evidence))
    refs=heldout_table({w["formula"] for r,w,l,e in supported})
    matcher=StructureMatcher(ltol=.20,stol=.30,angle_tol=5)
    passed=[]
    triples={}
    for r,w,l,e in supported:
        identity,ref,obj=structure_clear(r,w,refs,matcher)
        e.update(admission=identity,heldout_matches=ref,formula=w["formula"])
        if identity.startswith("CLEAR"):
            if l=="WINNER_ELIGIBLE":
                passed.append((r,w,"winner"))
            else:
                pending.append((r,w))
                triples[r["preference_id"]]=(r,w,e)
    clearance=sampled_replay(pending)
    for rec in clearance:
        r,w,e=triples[rec["id"]]
        e["admission"]="NEGATIVE_ADMITTED" if rec["success"] else "QUARANTINE_REPLAY_DISAGREEMENT"
        if rec["success"]:
            passed.append((r,w,"loser"))
    csv_out(DATA/"preference_admission.csv",audit)
    dump(DATA/"negative_replay.json",clearance)
    pairs=align_pairs(passed)
    dump(DATA/"pairs_pre_score.json",pairs)
    n=len(pairs)
    by=Counter(r["system"] for r in pairs)
    seeds=Counter(str(r["train_seed"]) for r in pairs if r["train_seed"] is not None)
    lens_a=np.array([r["winner_length"] for r in pairs])
    lens_b=np.array([r["loser_length"] for r in pairs])
    pooled=np.sqrt(.5*(lens_a.var()+lens_b.var())) if n else 0.
    smd=float((lens_a-lens_b).mean()/pooled) if pooled else None
    val=sum(r["split"]=="val" for r in pairs)
    checks=dict(total=n>=P["min_pairs"],conditions=sum(v>=P["min_pairs_per_supported_system"] for v in by.values())>=
                P["min_distinct_crystal_systems"],seed_coverage=len(seeds)>=P["min_train_seed_coverage"],
                max_condition_share=max(by.values(),default=0)/max(n,1)<=P["max_system_share"],
                length_smd=smd is not None and abs(smd)<=P["max_abs_length_smd"],
                unique=n==len({r["pair_id"] for r in pairs}),validation=val>=P["min_validation_pairs"])
    labels=Counter(l for r,w,l in passed)
    rounds=Counter((r["audited_source"],l) for r,w,l in passed)
    result=dict(passed=all(checks.values()),checks=checks,total_requests=len(all_),requests_by_source=dict(Counter(r["audited_source"] for r in all_)),
        candidate_stages=dict(Counter(e["candidate_stage"] for e in audit)),admission=dict(Counter(e["admission"] for e in audit)),
        labels=labels,labels_by_source={f"{k[0]}:{k[1]}":v for k,v in rounds.items()},
        pair_count=n,train_pairs=n-val,val_pairs=val,distinct_conditions=by,source_train_seeds=seeds,
        source_pairs=dict(Counter(r["source"] for r in pairs)),failure_pairs=dict(Counter(r["failure"] for r in pairs)),
        length_smd=smd,mean_length_w=float(lens_a.mean()) if n else None,mean_length_l=float(lens_b.mean()) if n else None,
        median_absolute_length_gap=float(np.median(abs(lens_a-lens_b))) if n else None,
        replay_attempted=len(clearance),replay_reproduced=sum(x["success"] for x in clearance),
        wall_s=time.monotonic()-t)
    dump(DATA/"preference_gate.json",result)
    print("PREFERENCE GATE",result,flush=True)


def sampled_replay(pending):
    if not pending:
        return []
    root=HERE/"runtime/pref_replay"
    root.mkdir()
    with ProcessPoolExecutor(max_workers=CPU_WORKERS,mp_context=get_context("fork"),
                             initializer=load_worker,initargs=(root,)) as pool:
        return list(pool.map(replay,pending))

if __name__=="__main__":
    main()
