"""Frozen SLI2Cry risk labels and seed/condition identity checks."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import random
import warnings

import numpy as np
import torch
from pymatgen.core import Composition,Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from slices.core import SLICES
from constraints import ELEMENTS

from io32 import DATA,D,M,HERE,ROOT,P26,P27,P31,dump,read,rows,member,seed,decode_completion
from preference31 import rank_detail

FROZEN_SOURCE=ROOT/"scripts/evaluate.py"


def expected_risk(score,labels,alpha,multiplicity=None):
    x=score.float()*alpha
    if multiplicity is not None:
        x=x+multiplicity.to(x.dtype).log()
    centered=x-x.amax(dim=-1,keepdim=True).detach()
    q=(centered-torch.logsumexp(centered,dim=-1,keepdim=True)).exp()
    return (q*labels).sum(dim=-1),q


def formula(words):
    start=next((i for i,w in enumerate(words) if w in ELEMENTS),None)
    if start is None:
        return None
    count=[]
    for m,w in enumerate(words[start:],start):
        if w not in ELEMENTS:
            break
        count.append(w)
    else:
        m=len(words)
    if any(w in ELEMENTS for w in words[m:]):
        return None
    return Composition(Counter(count)).reduced_formula


def label(rec,parser,syntax):
    body,first,phase=decode_completion(rec["token_ids"])
    assert (body or "",first,phase)==(rec["slices"],rec["first_eos"],rec["readout_status"])
    if phase!="OK":
        return None,phase,None
    comp=formula(body.split())
    r=rec["status"]
    if rec["reasonable"] and rec["full_reconstruction"]:
        if rec["composition"]!=comp:
            return None,"COMPOSITION_IDENTITY_DISAGREES",comp
        return 0,"REASONABLE",comp
    if rec["full_reconstruction"] and not rec["reasonable"]:
        if comp==rec["composition"] and (
            rec["collision"] or not 2<=rec["volume_per_atom_A3"]<=150 or rec["lattice_condition"]>30
        ):
            return 1,"GEOMETRY_GUARD",comp
        return None,"UNCONFIRMED_GEOMETRY_FAIL",comp
    if r=="SYNTAX_FAIL" and comp and not syntax(body):
        return 1,"SYNTAX_FAILURE",comp
    if r in ("PARSER_FAIL","NATIVE_GRAPH_REJECTED") and comp:
        errors=[]
        successes=[]
        for j in (33,78):
            state=np.random.get_state()
            np.random.seed(j)
            try:
                try:
                    parser.from_SLICES(body,strategy=4,fix_duplicate_edge=True)
                except (ValueError,IndexError,KeyError,TypeError) as e:
                    errors.append((type(e).__name__,str(e)))
                    continue
                except Exception as e:
                    if type(e) is not Exception or str(e) not in (
                        "Error: wrong edge indices", "Error: wrong edge label",
                        "Error: no valid element symbols found", "Error: space_group_num = None",
                    ):
                        raise
                    errors.append((type(e).__name__,str(e)))
                    continue
                if r=="NATIVE_GRAPH_REJECTED":
                    cause=rank_detail(parser)["cause"]
                    if cause!="UNKNOWN" and not parser.check_SLICES(body,strategy=4,dupli_check=False):
                        successes.append(cause)
            finally:
                np.random.set_state(state)
        if r=="PARSER_FAIL" and len(errors)==2 and errors[0]==errors[1]:
            return 1,"PARSER_FAILURE_REPEATED",comp
        if len(successes)==2 and successes[0]==successes[1]:
            return 1,successes[0],comp
    # Exceptions in a downstream numerical backend are kept in the denominator
    # without converting them into an unverified binary training label.
    return None,"AMBIGUOUS_"+r,comp


def assess(raw,protected=True):
    parser=SLICES(relax_model="none")
    from structure_eval import p14
    syntax=p14.syntax
    candidate=[]
    for r in raw:
        risk,cause,comp=label(r,parser,syntax)
        candidate.append(dict(sample_id=r["sample_id"],condition_id=r["condition_id"],split=r["split"],
            risk=risk,cause=cause,composition=comp,decoder=r["arm"],token_ids=r["token_ids"],
            content_eos=r["token_ids"][:r["first_eos"]+1] if r["first_eos"] is not None else None,
            first_eos=r["first_eos"],weight_sha=r["weight_sha"],rng=r["rng_seed"],
            model_condition=r["condition"],system=r["target_system"],
            endpoint=str(Path(r["evidence_dir"])/r["structure_json"]) if r["full_reconstruction"] else None))
    if not protected:
        return candidate
    bank=defaultdict(list)
    comp={r["composition"] for r in candidate if r["risk"] is not None}
    for a in rows(P26/"reports/P26_dataset_A_manifest.csv"):
        if a["Split"] in ("val","test") and a["Composition"] in comp:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                s=Structure.from_str(a["CIF"],fmt="cif")
            bank[a["Composition"]].append((a["Group_ID"],s))
    tool=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for r in candidate:
        if r["risk"] is None:
            continue
        check=bank[r["composition"]]
        r["heldout_check"]="DISJOINT_REDUCED_COMPOSITION"
        if check and r["endpoint"] is None:
            r.update(risk=None,cause="HELDOUT_FORMULA_WITHOUT_ENDPOINT",heldout_check="QUARANTINE")
        elif check:
            x=Structure.from_dict(read(r["endpoint"]))
            hits=[i for i,y in check if tool.fit(x,y) and tool.fit(y,x)]
            r["heldout_check"]="MATCHED:"+",".join(hits) if hits else "MATCHER_CLEAR"
            if hits:
                r.update(risk=None,cause="HELDOUT_GEOMETRY_MATCH")
    # Use a conservative identity supergroup for failures without geometry.
    protected_formulas={v["composition"] for v in candidate if v["risk"] is not None and v["split"]=="validation"}
    exact=defaultdict(set)
    for r in candidate:
        if r["risk"] is not None:
            exact[tuple(r["content_eos"])].add(r["risk"])
    groups=defaultdict(list)
    for r in candidate:
        if r["risk"] is None:
            continue
        if len(exact[tuple(r["content_eos"])])>1:
            r.update(risk=None,cause="EXACT_SEQUENCE_LABEL_CONFLICT")
        elif r["split"]=="train" and r["composition"] in protected_formulas:
            r.update(risk=None,cause="SHARED_WITH_VALIDATION_FORMULA")
        else:
            r["crystal_group"]=f"reduced_formula:{r['composition']}"
    return candidate


def catalog():
    train=rows(P27/"data_manifest/A_train.csv")
    assert len(train)==1847
    groups={p["Group_ID"] for p in train}
    assert not groups.intersection({p["Group_ID"] for p in rows(P27/"data_manifest/A_val.csv")})
    q=np.quantile([float(r["Energy"]) for r in train],(.25,.5,.75))
    pool=defaultdict(list)
    unique=set()
    for row in sorted(train,key=lambda r:seed("train_prompt",r["Group_ID"])):
        e=float(row["Energy"])
        s=row["Crystal_System"]
        k=(e,s)
        if k in unique:
            continue
        unique.add(k)
        pool[s,int(np.searchsorted(q,e))].append(row)
    # Deterministic round robin across eform quartiles and crystal-system strata.
    selected=[]
    while len(selected)<M["condition_pools"]:
        for k,b in sorted(pool.items()):
            if b and len(selected)<M["condition_pools"]:
                selected.append(b.pop(0))
    valid=set(sorted(range(len(selected)),key=lambda i:seed("validation_prompt",selected[i]["Group_ID"]))[:M["validation_pools"]])
    result=[dict(condition_id=f"cond:{i:03d}",anchor_group=r["Group_ID"],
                 target=float(r["Energy"]),system=r["Crystal_System"],split="validation" if i in valid else "train")
                 for i,r in enumerate(selected)]
    assert len(set((r["target"],r["system"]) for r in result))==len(result)
    dump(DATA/"condition_manifest.json",result)
    return result


def cpu_gate():
    from model24 import load_m1
    for k in ("data/p30_request_index.json","data/negative_replay.json"):
        member(P31,P31/k)
    witness=read(P31/"data/negative_replay.json")
    assert len(witness)==101 and all(r["success"] for r in witness)
    pp=read(P31/"data/p30_request_index.json")
    old=[dict(r,condition_id=r["condition_key"],split="history") for r in pp if r["arm"] in ("C0","C2")]
    labels=assess(old,protected=False)
    by=defaultdict(set)
    for r,q in zip(old,labels,strict=True):
        if q["risk"] is not None:
            by[r["arm"],r["weight_sha"],r["condition_id"]].add(q["risk"])
    did=Counter((r["decoder"],str(r["risk"])) for r in labels)
    initial={}
    for s in (42,43,44):
        m,rec=load_m1("eform",s)
        initial[str(s)]=rec
        del m
    torch.set_num_threads(2)
    x=torch.tensor([-50000.,-50008.,-50002.],requires_grad=True)
    r=torch.tensor([0.,1.,0.])
    z,q=expected_risk(x,r,.02)
    z.backward()
    assert torch.isfinite(x.grad).all() and torch.isclose(q.sum(),torch.tensor(1.),atol=1e-5)
    y=torch.tensor([-50000.,-50008.],requires_grad=True)
    z2,probs=expected_risk(y,r[:2],.02,torch.tensor([2.,1.]))
    a=torch.tensor([-50000.,-50008.,-50000.],requires_grad=True)
    z3,_=expected_risk(a,r,.02)
    assert torch.isclose(z2,z3,atol=2e-5)
    z2.backward(); z3.backward()
    assert torch.isclose(y.grad[0],a.grad[0]+a.grad[2],atol=2e-6)
    num={mode:sum(len(v)==2 for k,v in by.items() if k[0]==mode) for mode in ("C0","C2")}
    assert num["C0"]>=12
    pool=catalog()
    dump(DATA/"mrt_cpu_gate.json",dict(passed=True,n_archive=len(labels),label_counts={f"{k[0]}:{k[1]}":v for k,v in did.items()},
          historical_mixed=num,source_vetted_negative_replays=len(witness),
          initial_weights=initial,condition_count=len(pool),cpu_math=dict(duplication_equivalent=True,finite_gradient=True,
          correct_first_eos=True,finite_large_logscore=True),note="historical counts are pre-protected diagnostic only"))
    print("CPU MRT READY",num,did,flush=True)


def finalize(runs):
    verdict=assess(runs)
    by=defaultdict(list)
    for r in verdict:
        by[r["condition_id"]].append(r)
    sets=[]
    roster={r["condition_id"]:r for r in read(DATA/"condition_manifest.json")}
    for k,lot in sorted(by.items()):
        assert len(lot)==M["candidates_per_condition"]
        clean=[r for r in lot if r["risk"] is not None]
        if {r["risk"] for r in clean}=={0,1}:
            # Keep every occurrence of repeated sequences to preserve multiplicity.
            sets.append(dict(meta=roster[k],items=clean))
    counts=Counter(d["meta"]["split"] for d in sets)
    assert len(verdict)==M["condition_pools"]*M["candidates_per_condition"]
    controls=dict(train=counts["train"]>=M["min_train_mixed_pools"],
                  validation=counts["validation"]>=M["min_val_mixed_pools"])
    pos={r["composition"] for r in verdict if r["split"]=="train" and r["risk"] is not None}
    val={r["composition"] for r in verdict if r["split"]=="validation" and r["risk"] is not None}
    assert pos.isdisjoint(val)
    dump(DATA/"risk_labels.json",verdict)
    dump(DATA/"mixed_pools.json",sets)
    dump(DATA/"mrt_risk_gate.json",dict(passed=all(controls.values()),mixed=dict(counts),gates=controls,
          labels={str(k):v for k,v in Counter(r["risk"] for r in verdict).items()},
          reasons=dict(Counter(r["cause"] for r in verdict)),raw=len(verdict),
          composition_holdout_proven=True))
    print("CPU RISK GATE",counts,controls,flush=True)

if __name__=="__main__":
    cpu_gate()
