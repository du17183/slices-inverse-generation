"""Exercise the real vocabulary, prefix transducer and native checkpoint on CPU."""
import copy
from collections import Counter
import hashlib
import json
import random

import numpy as np
import torch

from common37 import DATA,HERE,P36,P17,P27,ROOT,PLAN,STOI,VOCAB,BOS,EOS,WINDOW,TC
from common37 import arch_state,teacher_logp,gkd,decision_batch,digest,dump,read,rows,native,requests,group_cohort
from common36 import distill
from syntax35 import read_records,native_records,parse
from constraints import Grammar
from rollout37 import Scan
from model24 import load_m1
from core import vocab_for


def prefix_gate(g):
    collected=[]
    for split in ("val","train"):
        rr=read_records(split)
        r=random.Random(37177+len(collected))
        r.shuffle(rr)
        chosen=rr[:90] if split=="val" else rr[:45]
        if split=="train":
            with_cap=[x for x in rr if len(x["node_positions"])==20]
            assert with_cap
            chosen+=with_cap[:10]
        for rec in chosen:
            count=len(rec["features"])
            buckets={0,count-1}
            forced=next((x["pos"] for x in rec["features"] if x["prefix"]["n"]==20),None)
            if forced is not None:
                buckets.add(forced)
            for phase in ("atoms","second","image","edge"):
                p=[x["pos"] for x in rec["features"] if x["prefix"]["phase"]==phase]
                if p:
                    buckets.add(r.choice(p))
            # Include a prefix immediately before node coverage becomes complete.
            before=[x["pos"] for x in rec["features"] if x["prefix"]["phase"]=="image"
                    and 0<x["prefix"]["n"]-x["prefix"]["coverage_bits"].bit_count()<=2]
            if before:
                buckets.add(r.choice(before))
            collected.append((rec,buckets))
    counts=Counter()
    for rec,buckets in collected:
        tokens=rec["raw"].split(" ")
        _,a,edges=parse(tokens,g)
        assert native_records(g,tokens)==(a,edges)
        scan=Scan(g)
        for t,f in enumerate(rec["features"]):
            k=scan.legal(t)
            if t in buckets:
                assert k==f["candidates"]
                fp=f["prefix"]
                state=scan.record()
                assert all(state[x]==fp[x] for x in ("phase","header","n"))
                assert state["covered"]==fp["coverage_bits"] and state["edges"]==fp["completed_edges"]
                if fp["phase"] in ("second","image"):
                    assert state["u"]==fp["u"]
                if fp["phase"]=="image":
                    assert state["v"]==fp["v"]
                counts["checked"]+=1
                counts["phase:"+scan.native.phase]+=1
                counts["capped"]+=int(scan.native.n==20)
                counts["near_coverage"]+=int(0<scan.native.n-len(scan.native.covered)<=2)
                counts["legal_eos"]+=int(EOS in k)
            scan.action(t,f["id"],k)
        assert scan.ended and scan.first is None and scan.empty is None
    assert counts["checked"]>=500 and counts["capped"] and counts["near_coverage"] and counts["legal_eos"]
    return dict(counts,source_sequences=len(collected),native_parse_oriented_match=len(collected))


def fixtures(g):
    tests={
        "first_bad_endpoint":("Na Cl 3","NODE_OUT_OF_RANGE"),
        "second_bad_endpoint":("Na Cl 0 3","NODE_OUT_OF_RANGE"),
        "early_eos":("Na Cl 0 0 +oo <","EARLY_EOS"),
        "invalid_periodic":("Na Cl 0 1 Cl","WRONG_PERIODIC_TOKEN_OR_BUDGET"),
        "partial_eos":("Na Cl 0 <","EOS_IN_PARTIAL_EDGE"),
    }
    details={}
    for key,(seq,kind) in tests.items():
        s=Scan(g)
        proper=None
        for t,w in enumerate(seq.split()):
            allow=s.legal(t)
            assert allow
            proper=s.record()
            s.action(t,STOI[w],allow)
        assert s.first["reason"]==kind and s.first["legal_teacher_exists"]
        assert s.record()==proper and s.legal(t+1) is None
        details[key]=s.first
    s=Scan(g)
    assert s.legal(WINDOW)==[] and s.empty==WINDOW
    try:
        teacher_logp(torch.randn(1,10),torch.zeros((1,10),dtype=torch.bool))
    except ValueError:
        details["empty_legal_set"]={"refused":True}
    else:
        raise AssertionError("Empty support accepted")
    return details


def distributions(g):
    old=read(P36/"data/teacher_candidate_manifest.json")
    sample=[r for r in old if r["D1"]][:2]
    recordings=[]
    for r in sample:
        f=P36/"runs/teacher"/r["prob_file"]
        assert digest(f)==r["prob_sha"]
        with np.load(f,allow_pickle=False) as a:
            n=len(r["ids"])
            index=r["prob_row"]
            z=torch.from_numpy(a["logits"][index,:n].copy())
            valid=torch.from_numpy(a["legal"][index,:n].copy())
            q=torch.from_numpy(a["kd_logp"][index,:n].copy())
            assert a["drawn"][index,:n].tolist()==r["ids"]
        scan=Scan(g)
        for t,idx in enumerate(r["ids"]):
            k=scan.legal(t)
            assert k==torch.where(valid[t])[0].tolist()
            scan.action(t,idx,k)
        assert scan.ended
        fresh=teacher_logp(z,valid)
        assert torch.allclose(fresh.exp(),q.exp(),atol=1e-6,rtol=0)
        # A nontrivial student and same temperature targets exercise P36 reduction.
        student=z+torch.linspace(-.2,.2,z.shape[-1])
        a=gkd(student,q,beta=0).mean()
        baseline=distill(student,q,TC).mean()
        assert abs(float(a-baseline))<=1e-7
        js=gkd(student,q)
        rec=dict(sample_id=r["sample_id"],tokens=n,teacher_file=r["prob_file"],
            probability_error=float((fresh.exp()-q.exp()).abs().max()),
            forward_kl_reduction_error=float(abs(a-baseline)),jsd=float(js.mean()))
        assert js.isfinite().all()
        recordings.append(rec)
    return recordings


def gradient(g):
    teacher,identity=load_m1("eform",PLAN["seed"])
    teacher.eval().requires_grad_(False)
    student=copy.deepcopy(teacher).eval()
    student.head.requires_grad_(True)
    assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(teacher.parameters(),student.parameters()))
    keys=native("train")[:2]
    rr=[dict(r,ids=r["ids"][:11+i*7]) for i,r in enumerate(keys)]
    # Include a first illegal action in a short padded row.
    rr[0]["ids"][-1]=BOS
    x,y,valid,prop,sym=decision_batch(rr,"cpu")
    assert x[0,len(rr[0]["ids"]):].tolist()==[EOS]*(x.size(1)-len(rr[0]["ids"]))
    assert not (x[0,1:]==BOS).any()
    m=torch.zeros((*valid.shape,len(VOCAB)),dtype=torch.bool)
    for i,row in enumerate(rr):
        sc=Scan(g)
        for t,tok in enumerate(row["ids"]):
            k=sc.legal(t)
            assert k
            m[i,t,k]=True
            sc.action(t,tok,k)
        if i==0:
            assert sc.first is not None and sc.first["token_id"]==BOS
    before=arch_state(teacher)
    sd=arch_state(student)
    assert sd==before
    with torch.no_grad():
        zt=teacher(x,prop=prop,sym=sym)[0]
        q=teacher_logp(zt[valid],m[valid])
        student_c2=teacher_logp(zt[valid],m[valid]).exp()
    logits=student(x,prop=prop,sym=sym)[0]
    logits.retain_grad()
    assert logits[valid].float().softmax(-1).min()>0
    assert torch.allclose(q.exp().sum(-1),torch.ones(len(q)),atol=2e-6)
    assert torch.equal(q.exp(),student_c2) and not q.exp()[~m[valid]].any()
    L=gkd(logits[valid],q)
    assert L.isfinite().all()
    nll=L.mean()
    nll.backward()
    assert (logits.grad[~valid]==0).all()
    assert (logits.grad[valid][~m[valid]]>0).all()
    norm=student.head.weight.grad.norm().item()
    assert norm>0
    torch.optim.SGD(student.head.parameters(),lr=1e-3).step()
    assert all(p.grad is None for p in teacher.parameters()) and arch_state(teacher)==before
    assert arch_state(student)!=sd
    # Change future tokens and compare unchanged earlier native teacher queries.
    shifted=x.clone()
    t=5
    shifted[:,t+1:]=(shifted[:,t+1:]+17)%len(VOCAB)
    with torch.no_grad():
        a=teacher(shifted,prop=prop,sym=sym)[0][:,:t+1]
    future=(a-zt[:,:t+1]).abs().max().item()
    assert future<=2e-5
    return dict(tested_tokens=int(valid.sum()),nonzero_gradient=norm,teacher_frozen=True,
        student_updated=True,teacher_state_before_after=before,student_initial_sha=identity["sha256"],
        future_max_logit_diff=future,first_bad_target_included=True,padding_no_gradient=True,
        first_bad_action_not_in_teacher_input=True)


def main():
    torch.set_num_threads(6)
    manifest={}
    old=read(P36/"data/identities.json")
    for seed in (42,43,44):
        item=old[str(seed)]
        assert digest(ROOT/item["checkpoint"])==item["sha256"] and vocab_for("eform",seed)==STOI
        assert item["C2_sha"]==digest(ROOT/"p15_20261122/src/constraints.py")
        assert item["eos_sha"]==digest(ROOT/"experiments/P28_fudge_mbr/src/readout28.py")
        manifest[str(seed)]=item
    manifest["cache_sha"]=digest(ROOT/"experiments/P33_exact_speculative_decoding/src/cache33.py")
    manifest["data"]={s:digest(P27/"data_manifest"/f"A_{s}.csv") for s in ("train","val","test")}
    train,val=native("train"),native("val")
    test={r["Group_ID"] for r in rows(P27/"data_manifest/A_test.csv")}
    tr={r["group"] for r in train}
    va={r["group"] for r in val}
    assert len(tr)==1847 and len(va)==238 and len(test)==238 and not (tr&va or tr&test or va&test)
    candidates=read(P36/"data/teacher_candidate_manifest.json")
    assert all(x["source_condition_id"] in tr for x in candidates)
    train_groups={r["condition_id"] for r in read(P36/"data/teacher_requests.json")}
    assert train_groups <= tr
    prior=read(P36/"data/training_schedule_lock.json")
    assert digest(P36/"data/teacher_candidate_manifest.json")==prior["source_sha"]
    manifest["P36_teacher_manifest_sha"]=prior["source_sha"]
    manifest["eligible"]={"train":len(tr),"val":len(va),"test_only_exclusion":len(test),
                          "P36_reusable_conditions":len(train_groups)}
    g=Grammar(STOI)
    p=prefix_gate(g)
    negatives=fixtures(g)
    ds=distributions(g)
    grad=gradient(g)
    dump(DATA/"model_and_data_lock.json",manifest)
    roster=group_cohort(val,PLAN["eval_groups"],"P37 pilot validation")
    dump(DATA/"eval_requests.json",requests(roster,PLAN["eval_repeat"],"P37_eval"))
    dump(DATA/"train_conditions.json",[r for r in train if r["group"] in train_groups])
    dump(DATA/"cpu_gate.json",dict(passed=True,prefix_check=p,fixtures=negatives,
        p36_replay=ds,gradient=grad,design_sha=digest(HERE/"config/design.json")))
    print("CPU P37 contracts passed",p,grad,flush=True)


if __name__=="__main__":
    main()
