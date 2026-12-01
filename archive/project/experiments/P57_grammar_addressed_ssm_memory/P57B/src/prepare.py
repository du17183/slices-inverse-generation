"""Freeze exact batches, causal routes, history SHA and independent generation requests."""
import gzip
import json
import os
import shutil
import subprocess
from hashlib import sha256

import numpy as np
import torch

from data45 import START, START_SHA, get, STOI, VOCAB
from model_cache import GrammarTrack, load_model
from memory import Adapter
from study46 import PLAN as HISTPLAN, schedule

from common import DATA, HERE, INIT, EXP, P46, P48, P57, PLAN, HIST, dump, file_hash, read, state_hash
from gasrm57b import Extended, make_route


def rows_for(which):
    with gzip.open(DATA/f"{which}.jsonl.gz","rt") as stream:
        return list(map(json.loads,stream))


def seed_for(batch):
    digest=sha256(f"SLICES-P57B-20261125:42:paired:{batch}".encode()).digest()
    return int.from_bytes(digest[:8],"big")%(2**32)


@torch.no_grad()
def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    prereg=HERE/"manifests/design.sha256"
    subprocess.run(["sha256sum","-c","--quiet",str(prereg)],cwd=HERE,check=True)
    subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=P57,check=True)
    subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=EXP/"P56_innovation_discovery",check=True)
    assert file_hash(START)==START_SHA
    assert all(PLAN[k]==HISTPLAN[k] for k in ("updates","batch","weight_decay","betas"))
    assert PLAN["learning_rate"]==HISTPLAN["lr"] and PLAN["clip_norm"]==HISTPLAN["gradient_clip"]
    hist_evidence={a:read(p.parent/"identities.json")["model_sha"] for a,p in HIST.items()}
    assert all(file_hash(HIST[a])==digest for a,digest in hist_evidence.items())
    eq=dict(A0=read(P46/"runs/seed_42/M3/receipt.json"),W3=read(P48/"runs/W3/receipt.json"))
    assert eq["A0"]["counts"]["input_tokens"]==eq["W3"]["counts"]["input_tokens"]==9266069
    assert eq["A0"]["data_order_sha"]==eq["W3"]["schedule_sha"] and eq["A0"]["init_sha"]==eq["W3"]["initial_sha"]==START_SHA
    g=GrammarTrack()
    split={}
    from collections import Counter
    for common_split in ("A_train","A_val"):
        out=[]
        roles=Counter()
        for row in get(common_split):
            decl,query,events=make_route(row["ids"],g)
            if events[-1].role!="EOS":
                raise ValueError(f"Bad historical syntax {row['group']}")
            pos={e.write:e.position for e in events if e.write>=0}
            age=[-1]*(len(events)-1)
            label_role=("header","NODE","U","V","PERIOD","EOS")
            for t,e in enumerate(events[1:]):
                want=label_role[row["roles"][t]]
                if want not in ("header",e.role):
                    raise ValueError(f"Frozen role mismatch {row['group']} {t} expected {want} got {e.role}")
                roles[want]+=1
                if want in ("U","V"):
                    age[t]=e.position-pos[int(VOCAB[row["ids"][e.position]])]
            out.append(dict(row,decl=decl,query=query,age=age))
        split[common_split]=dict(rows=len(out),labels=dict(roles))
        with gzip.open(DATA/f"{common_split}.jsonl.gz","wt",compresslevel=2) as f:
            for row in out:
                f.write(json.dumps(row,separators=(",",":"))+"\n")
    train=rows_for("A_train")
    seq=P46/"data/schedule_42.npy"
    assert file_hash(seq)==eq["A0"]["data_order_sha"]
    order=np.load(seq,allow_pickle=False)
    assert np.array_equal(order,schedule(len(train),42))
    assert sum(len(train[i]["ids"])-1 for i in order.flat)==9266069
    shutil.copyfile(seq,DATA/"schedule_42.npy")
    previous=read(P46/"data/roster.json")
    chosen=previous["42"]
    assert len(chosen)==500 and len({r["crystal_group"] for r in chosen})==50
    old_seeds={r["rng"] for rows in previous.values() for r in rows}
    rows=[]
    for i,row in enumerate(chosen):
        rng=seed_for(i//20)
        assert rng not in old_seeds
        rows.append(dict(row,request_id=f"P57B-{i:04}",rng=rng))
    assert len({r["rng"] for r in rows})==25
    dump(DATA/"requests.json",rows)
    torch.set_num_threads(1)
    torch.manual_seed(PLAN["adapter_seed"])
    # P57-A created adapter after loading a MatterGPT instance; reproduce RNG ordering.
    stock=load_model()
    del stock
    adapter=Adapter("torch")
    assert float(adapter.alpha.detach())==0.
    torch.save(adapter.state_dict(),INIT)
    hashes={}
    for arm in ("A1","A2","A3"):
        torch.manual_seed(PLAN["rng"])
        m=Extended(arm)
        hashes[arm]={k:state_hash(v.state_dict()) for k,v in
                     (("base",m.base),("K2",m.extra),("SSM_memory",m.adapter))}
        del m
    assert hashes["A1"]==hashes["A2"]==hashes["A3"]
    freeze=dict(seed42_train=True,init_hashes=hashes,init_file_sha=file_hash(INIT),history=hist_evidence,
                P56_SHA=file_hash(EXP/"P56_innovation_discovery/SHA256SUMS"),
                P57A_SHA=file_hash(P57/"SHA256SUMS"),splits=split,
                schedule_sha=file_hash(DATA/"schedule_42.npy"),requests_sha=file_hash(DATA/"requests.json"),
                original_input_tokens=9266069,request_groups=50,request_batches=25,
                val_m1_clock=read(P46/"runs/seed_42/M1/receipt.json")["counts"]["step_s"],
                sha_locked={str(p.relative_to(HERE)):file_hash(p) for p in
                            [DATA/"schedule_42.npy", DATA/"A_train.jsonl.gz", DATA/"A_val.jsonl.gz",
                             DATA/"requests.json",INIT,HERE/"config/locked.json"]})
    dump(HERE/"manifests/frozen.json",freeze)
    print(json.dumps(freeze,indent=2),flush=True)


if __name__=="__main__":
    main()
