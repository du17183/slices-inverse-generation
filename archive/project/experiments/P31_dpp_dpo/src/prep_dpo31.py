"""Cache exact reference and source likelihoods, and freeze an equal-token pilot."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from io31 import DATA,D,EOS,P27,ROOT,STOI,digest,dump,read,rows,seed
from loss31 import pack,token_lps
from model24 import load_m1
from score31 import model_for
from preference31 import all_sources

CONFIG=D["pilot"]
DEVICE="cpu"


def task_record(r):
    return dict(target_ids=r["token_ids"][:r["first_eos_latest"]+1],
                target=r["condition"]["formation_energy_per_atom"],system=r["target_system"])


@torch.inference_mode()
def forward(model,records):
    model.eval()
    result={}
    for i in range(0,len(records),8):
        batch=records[i:i+8]
        x,y,p,system,mask=pack(batch,DEVICE)
        vals=token_lps(model(x,prop=p,sym=system)[0],y,mask)
        assert torch.isfinite(vals).all()
        for row,v in zip(batch,vals.tolist(),strict=True):
            result[row["id"]]=v
    return result


def original_scores(leaf):
    torch.set_num_threads(4)
    r=leaf[0]
    mode=r["audited_source"]
    if mode=="P27@P28":
        from model27 import model,read_weight
        path=P27/"runs"/str(r["train_seed"])/r["model_arm"]/"model.pt"
        assert digest(path)==r["pref_weight"]
        m=model()
        m.load_state_dict(read_weight(path),strict=True)
        norm=read(P27/"data_manifest/data_lock.json")["normalization"]
        condition=lambda x:(x-norm["mean"])/norm["sd"]
    else:
        if mode=="P30-B":
            ck=Path(r["source_file"]).parents[1]/"model.pt"
            origin="P30-B"
        else:
            ck="experiments/baseline_eform_seed"+str(r["train_seed"])+"/baseline.pt"
            origin="P30-A"
        m=model_for(dict(cohort=origin,task="eform",train_seed=r["train_seed"],weight_sha=r["pref_weight"],model_path=str(ck)))
        condition=lambda x:x
    scores=[]
    for row in leaf:
        info=task_record(row)
        info.update(id=row["preference_id"],target=condition(info["target"]))
        scores.append(info)
    return forward(m,scores)


def exact_lengths(pool,prescribed,rng):
    """Sample full sequences with exact total target budget and row count."""
    by=defaultdict(list)
    for key,row in pool.items():
        by[len(row["target_ids"])].append(key)
    choices=sorted(by)
    initial=[min(choices,key=lambda j:(abs(j-k),j)) for k in prescribed]
    total=sum(prescribed)
    if sum(initial)==total:
        shape=initial
    else:
        for max_tail in (8,16,32,64,128,len(initial)):
            tail=min(len(initial),max_tail)
            front=initial[:-tail]
            target=total-sum(front)
            if target<tail*min(choices) or target>tail*max(choices):
                continue
            possible=[1]
            bound=(1<<(target+1))-1
            for _ in range(tail):
                reachable=0
                for k in choices:
                    reachable|=possible[-1]<<k
                possible.append(reachable&bound)
            if not (possible[-1]>>target)&1:
                continue
            shape=front.copy()
            for j in range(tail,0,-1):
                allow=[k for k in choices if k<=target and (possible[j-1]>>(target-k))&1]
                want=prescribed[len(shape)]
                k=min(allow,key=lambda i:(abs(i-want),i))
                shape.append(k)
                target-=k
            assert target==0
            break
        else:
            raise ValueError("No full-sequence exact-token allocation")
    assert len(shape)==len(prescribed) and sum(shape)==total
    # Cycle through candidates of the same length before reusing them.
    seq=[]
    seen=Counter()
    for k in shape:
        if seen[k]%len(by[k])==0:
            rng.shuffle(by[k])
        seq.append(by[k][seen[k]%len(by[k])])
        seen[k]+=1
    return seq


def budget(pairs):
    train=[r for r in pairs if r["split"]=="train"]
    rng=random.Random(seed("pilot_equal_supervision"))
    look={r["pair_id"]:r for r in train}
    ids=list(look)
    n_pairs=CONFIG["updates"]*4
    p3=[]
    while len(p3)<n_pairs:
        shuffled=ids.copy()
        rng.shuffle(shuffled)
        p3.extend(shuffled)
    p3=p3[:n_pairs]
    winner={r["pair_id"]:dict(target_ids=r["winner"],target=r["condition"]["formation_energy_per_atom"],
                              system=r["system"]) for r in train}
    mdata={}
    for r in rows(P27/"data_manifest/A_train.csv"):
        mdata[r["Group_ID"]]=dict(target_ids=[*[STOI[w] for w in r["SLICES"].split()],EOS],
                target=float(r["Energy"]),system=r["Crystal_System"])
    ww=[look[k]["winner_length"] for k in p3]
    ll=[look[k]["loser_length"] for k in p3]
    steps=CONFIG["updates"]
    def chunks(a,k):
        return [a[i*k:(i+1)*k] for i in range(steps)]
    matched=exact_lengths(winner,ll,rng)
    c1_target=[l for i in range(0,n_pairs,4) for l in (*ww[i:i+4],*ll[i:i+4])]
    m1=exact_lengths(mdata,c1_target,rng)
    run=dict(P1=chunks(m1,8),P2=[a+b for a,b in zip(chunks(p3,4),chunks(matched,4))],P3=chunks(p3,4))
    def tok(arm):
        if arm=="P3":
            return sum(len(look[i][k]) for step in run[arm] for i in step for k in ("winner","loser"))
        return sum(len((mdata if arm=="P1" else winner)[i]["target_ids"]) for step in run[arm] for i in step)
    out={a:tok(a) for a in run}
    assert len(set(out.values()))==1 and set(len(v) for v in run.values())=={steps}
    assert set(p3)==set(look)
    dump(DATA/"pilot_batch_manifest.json",dict(schedule=run,tokens=out,updates=steps,pairs_per_step=4,
               loss_rows_each=8,reference_sha=read(DATA/"reference_receipt.json")["sha256"],
               notes="P2 sees exact same mandatory winners as P3 plus winner substitutes for all losers from same pool. Native sequences are whole. Early per-update token lengths may differ; grand totals and physical rows match."))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    gate=read(DATA/"preference_gate.json")
    p=read(DATA/"pairs_pre_score.json")
    if not p:
        dump(DATA/"pairs_scored.json",[])
        return
    torch.set_num_threads(4)
    m,identity=load_m1("eform",CONFIG["train_seed"])
    prepared=[]
    for q in p:
        for lab in ("winner","loser"):
            prepared.append(dict(id=q[lab+"_id"],target_ids=q[lab],
                          target=q["condition"]["formation_energy_per_atom"],system=q["system"]))
    ref=forward(m,prepared)
    raw={r["preference_id"]:r for r in all_sources()}
    grouped=defaultdict(list)
    for r in prepared:
        src=raw[r["id"]]
        grouped[src["audited_source"],src["pref_weight"]].append(src)
    original={}
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        for score in pool.map(original_scores,grouped.values()):
            original.update(score)
    assert len(original)==len(ref)==len(prepared)
    sh=identity["sha256"]
    for r in p:
        for label in ("winner","loser"):
            rid=r[label+"_id"]
            r["source_"+label+"_logp"]=original[rid]
            r["reference_"+label+"_logp"]=ref[rid]
        r["reference_sha"]=sh
    dump(DATA/"pairs_scored.json",p)
    dump(DATA/"reference_receipt.json",dict(**identity,rows=len(prepared),policy_seq_logp_eval_dtype="float32",
         objective_upstream="DPO sum; first EOS included",wall_s=time.monotonic()-start))
    if gate["passed"]:
        budget(p)
    print("DPO ref/behavior scores complete",len(p),"data gate",gate["passed"],flush=True)

if __name__=="__main__":
    main()
