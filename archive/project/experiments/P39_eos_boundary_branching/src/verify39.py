"""Audit parent cohort isolation, exact C2 branching rules, and artifact completeness."""
import argparse
import ast
from collections import Counter,defaultdict
from pathlib import Path
import re

import numpy as np

from core39 import *


def verify(stage,full):
    runs=RUN/stage
    source=read(DATA/"frozen_inputs.json")
    for row in source["checkpoints"].values():
        assert digest(Path(row["checkpoint"]))==row["sha256"]
    for f,sha in source["frozen_sources"].items():
        assert digest(ROOT/f)==sha
    backend=read(DATA/"backend_and_references_sha.json")
    for f,info in backend.items():
        assert digest(ROOT/f)==info["sha256"]
    units=read(runs/"prefix_manifest.json")
    r=read(runs/"generation_receipt.json")
    assert digest(runs/"prefix_manifest.json")==r["prefix_manifest_sha"]
    actual={u["unit_id"]:u for u in units}
    counts=Counter(); index={}
    histories={}
    masks=Masks(g:=Grammar(STOI))
    pp=read(OLD/"data/counterfactual_selection.json")
    denied=set()
    for x in pp["positions"]:
        if x["category"]=="EOS":
            p=ROOT/"experiments/P30_constrained_decoding/runs/C2"/x["block"]/"raw.json"
            row=next(v for v in read(p) if v["sample_id"]==x["sample_id"])
            denied.add(prefix_identity(x,row["token_ids"][:x["position"]]))
    old_confirm=set()
    if stage.startswith("confirm"):
        old_confirm={x["prefix_id"] for x in read(RUN/"pilot_v1_s42/prefix_manifest.json")}
    for task in TASKS:
        for p in read(runs/f"parents_{task}.json"):
            histories[p["parent_request_id"]]=p
    assert len(actual)==len({x["parent_request_id"] for x in units})==len({x["prefix_id"] for x in units})
    pairs=defaultdict(dict)
    prob_out=[]
    for u in units:
        t=u["ids"]
        parent=histories[u["parent_request_id"]]
        assert parent["token_ids"][:len(t)]==t
        assert any(v["prefix_id"]==u["prefix_id"] and v["state_sha"]==u["state_sha"] for v in parent["eligible_prefixes"])
        assert not ({u["prefix_id"]}&(denied|old_confirm))
        assert prefix_identity(u,t)==u["prefix_id"]
        c=make_cursor(g,t)
        assert hash_record(state_for(g,c))==u["state_sha"] and parse_boundary(g,c)[0]==c.n
        native=set(masks.allowed_ids(c,WINDOW-len(t)))
        assert native==set(u["legal_mask_ids"]) and EOS in native and len(native)>1
        q=np.zeros(N)
        for i,x in u["c2_support"].items():
            q[int(i)]=x
        cont=conditioned(q)
        assert np.allclose(1-q[EOS],u["p_continue"],atol=3e-7,rtol=0)
        assert cont[EOS]==0 and np.allclose(cont.sum(),1) and set(np.flatnonzero(cont))<=native
        prob_out.append(dict(unit=u["unit_id"],prefix_id=u["prefix_id"],p_eos=u["p_eos"],
             EOS_logit=u["EOS_logit"],p_continue=u["p_continue"],legal_mask=u["legal_mask_ids"],
             conditional_from_archived_native_q={str(i):float(cont[i]) for i in np.flatnonzero(cont)}))

    max_probability_error=0.
    for b in r["batches"]:
        path=HERE/b["raw"]
        rows=read(path)
        assert digest(path)==b["raw_sha"] and len(rows)==b["requests"]
        outcomes={x["sample_id"]:x for x in read(path.parent/"outcomes.json")} if full else {}
        for row in rows:
            key=(row["unit_id"],row["arm"],row["replicate"])
            assert key not in index
            index[key]=row["sample_id"]
            u=actual[row["unit_id"]]
            for k in ("condition","target_system","checkpoint","weight_sha","task","train_seed"):
                assert row[k]==u[k]
            ids=row["token_ids"]
            body,end,status=decode_completion(ids)
            assert (body or "",end,status)==(row["slices"],row["first_eos"],row["readout_status"])
            pairs[row["unit_id"]][row["arm"],row["replicate"]]=row
            if row["arm"] in ("B1","B2"):
                t=len(u["ids"])
                assert ids[:t]==u["ids"]
                if row["arm"]=="B2":
                    sp=next(x for x in prob_out if x["unit"]==u["unit_id"])
                    y=ids[t]
                    assert row["first_action"]==y
                    if row["replicate"]==0:
                        assert y==EOS and row["first_eos"]==t and all(v==EOS for v in ids[t+1:])
                        assert row["sampling_rng_seed"] is None
                    else:
                        assert y!=EOS and str(y) in sp["conditional_from_archived_native_q"]
                        error=abs(row["conditional_first_probability"]-sp["conditional_from_archived_native_q"][str(y)])
                        assert error<5e-5
                        max_probability_error=max(max_probability_error,error)
            if full:
                out=outcomes[row["sample_id"]]
                assert out["token_ids"]==ids
                if out["full_reconstruction"]:
                    assert (Path(out["evidence_dir"])/out["structure_json"]).is_file()
            counts[row["arm"]]+=1
    assert set(counts)==set(ARMS) and set(counts.values())=={2*len(units)}
    seeds=set()
    for x in pairs.values():
        groups=[x[a,i]["sampling_rng_seed"] for a in ("B0","B1","B3") for i in (0,1)]
        assert all(isinstance(s,int) for s in groups) and len(set(groups))==len(groups)
        assert seeds.isdisjoint(groups)
        seeds.update(groups)
        assert x["B1",1]["sampling_rng_seed"]==x["B2",1]["sampling_rng_seed"]
    dump(DATA/f"{stage}_probability_audit.json",dict(units=prob_out,p39_replay_conditional_selected_max_error=max_probability_error))
    receipt=dict(prefix_units=len(units),parents=len(histories),arms=counts,checkpoints=len(source["checkpoints"]),
                 max_continuation_probability_error=max_probability_error,p38_overlap=0,all_outputs_verified=full,
                 backend_sha_verified=len(backend))
    if full:
        required=set(re.findall(r"reports/P39_\w+\.(?:md|csv)",(HERE/"config/user_protocol.md").read_text()))
        assert len(required)==13
        for path in required:
            assert (HERE/path).stat().st_size>0,path
        for f in (HERE/"src").glob("*.py"):
            ast.parse(f.read_text(),str(f))
        for f in [HERE/"README.md",*sorted((HERE/"reports").glob("*.md"))]:
            for route in re.findall(r"\]\(([^)]+)\)",f.read_text()):
                if not route.startswith(("http://","https://","#")):
                    p=(f.parent/route.split("#",1)[0]).resolve()
                    if p not in {HERE/"SHA256SUMS",DATA/"artifact_validation.json"}:
                        assert p.exists(),(f,route)
        receipt["reports"]=len(required)
        dump(DATA/"artifact_validation.json",receipt)
    else:
        dump(DATA/f"{stage}_generate_audit.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage",default="pilot_v1_s42")
    p.add_argument("--complete",action="store_true")
    a=p.parse_args()
    verify(a.stage,a.complete)
