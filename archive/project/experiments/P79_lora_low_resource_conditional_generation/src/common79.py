"""P79 independent reproducibility, artifact, and dataset contracts."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import math
import time

import numpy as np
from common77 import CARDS,EXP,OLD,checkpoint,read,dump,sha,deadline

OUT=Path(__file__).resolve().parents[1]
P77=EXP/"P77_finetuning_capability_retention"
P78=EXP/"P78_independent_early_stopping_validation"
ARMS={"A1":("full","MLE","D25"),"A2":("full","K2","D25"),
      "A3":("lora","MLE","D25"),"A4":("lora","K2","D25"),
      "B1":("full","MLE","D100"),"B2":("full","K2","D100"),
      "B3":("lora","MLE","D100"),"B4":("lora","K2","D100")}
NEW=tuple(k for k in ARMS if k not in ("B1","B2"))
SALT=79042751
SEED=45042
BATCH=32
OPTIONS=dict(total_gpu_s=14400,train_seed=SEED,batch=BATCH,lr=.0001,betas=[.9,.95],weight_decay=.1,clip=1,
             rank=8,alpha=16,adapter_dropout=.05,conditions_trainable=False,
             time_relative_tolerance=.05,held_baseline_job_max_s=960,
             primary_target=-1.,half_width=.35,dev_n=100,test_n_preferred=500,comparability_n=100,
             strict_guard_pp=5.,tie_pp=1.,positive_pp=3.,noninferiority_pp=2.,boot_reps=4000,boot_seed=790141)


def phase(name):
    assert name in ("dev","test","comparability")
    return OUT/name


def roster(name):
    p=OUT/"manifests"/f"{name}_requests.json"
    assert sha(p)==read(phase(name)/"configs/execution_lock.json")["roster_sha256"]
    return read(p)


def arm_manifest(name):
    return read(phase(name)/"configs/cases.json")


def eval_inputs():
    return read(OUT/"manifests/validation_rows.json")


def load_training(group):
    assert group in ("D25","D100")
    rows=read(OUT/"manifests"/f"{group}_rows.json")
    schedule=np.load(OUT/"manifests"/f"{group}_tape.npy",allow_pickle=False)
    assert schedule.shape==(2000,BATCH) and min(schedule.ravel())>=0 and max(schedule.ravel())<len(rows)
    return rows,schedule


def uid(*a):
    return int.from_bytes(sha256(("P79-20261127-v1:"+":".join(map(str,a))).encode()).digest()[:8],"big")


def seen_sampling():
    r=read(OLD/"manifests/requests.json")+read(P78/"manifests/dev_requests.json")+read(P78/"manifests/test_requests.json")
    active={q["rng"] for q in r}
    b=read(OLD/"generation/benchmark/block_000.json")["records"]
    active.update(v["rng_seed"] for v in b)
    for k in ("dev","test","comparability"):
        p=OUT/"manifests"/f"{k}_requests.json"
        if p.exists():
            active.update(q["rng"] for q in read(p))
    return active


def new_roster(name,n):
    assert n%20==0
    occupied=seen_sampling()
    val=sorted(eval_inputs(),key=lambda q:uid(name,"system",q["group"]))
    rows=[]; audit=[]
    for g in range(n//20):
        retry=0
        v=uid(name,"draw",g,retry)%(2**32)
        while v in occupied:
            retry+=1
            v=uid(name,"draw",g,retry)%(2**32)
        occupied.add(v)
        audit.append(dict(batch=g,rng=v,collision_retries=retry))
        for j in range(20):
            row=val[4*g+j//5]
            k=len(rows)
            rows.append(dict(candidate_id=k,request_id=f"P79-{name.upper()}-{k:04d}",batch_id=g,rng=v,
                target_system=row["system"],validation_prompt_source=row["group"],
                crystal_group=f"P79-{name}-{g:02d}",condition={"formation_energy_per_atom":-1.}))
    return rows,audit


def freeze_panel(name,n,cases):
    out=phase(name)
    location=OUT/"manifests"/f"{name}_requests.json"
    assert not location.exists()
    rows,audit=new_roster(name,n)
    dump(location,rows)
    dump(OUT/"manifests"/f"{name}_seed_audit.json",audit)
    dump(out/"configs/execution_lock.json",dict(requests_per_case=n,roster_sha256=sha(location)))
    dump(out/"configs/cases.json",cases)
    for folder in ("reconstruction","runtime"):
        (out/folder).mkdir(exist_ok=True)


def prepare():
    from pymatgen.core import Element
    from data45 import get,STOI,START,START_SHA
    from trainx import SCHEDULE
    inv={v:k for k,v in STOI.items()}
    train=get("A_train")
    valid=get("A_val")
    assert len(train)==1847 and len(valid)==238 and sha(START)==START_SHA
    assert not {r["group"] for r in train}&{r["group"] for r in valid}
    others={}
    archive=EXP/"P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
    with archive.open() as f:
        others={q["Group_ID"]:q for q in csv.DictReader(f)}
    for r in train:
        words=[inv[i] for i in r["ids"]]
        atoms=[]
        found=False
        for w in words:
            if Element.is_valid_symbol(w):
                found=True
                atoms.append(w)
            elif found:
                break
        assert atoms and math.isfinite(r["energy"])
        old=others[r["group"]]
        r.update(nodes=len(atoms),composition=old["Composition"],cif_sha256=old["CIF_SHA256"])
    assert len({r["cif_sha256"] for r in train})==len(train)
    energy=np.percentile([q["energy"] for q in train],[25,50,75]).tolist()
    length=np.percentile([len(q["ids"]) for q in train],[33.3,66.7]).tolist()
    buckets=defaultdict(list)
    for i,r in enumerate(train):
        k=(r["system"],int(np.searchsorted(energy,r["energy"])),int(np.searchsorted(length,len(r["ids"]))),
                       int(np.searchsorted([4,8],r["nodes"])))
        buckets[k].append(i)
    rng=np.random.default_rng(SALT)
    total=round(.25*len(train))
    quota={k:len(v)//4 for k,v in buckets.items()}
    ties={k:float(rng.random()) for k in buckets}
    ranked=sorted(buckets,key=lambda k:(-(len(buckets[k])%4),ties[k],k))
    for k in ranked[:total-sum(quota.values())]:
        quota[k]+=1
    ii=sorted(i for k,v in sorted(buckets.items()) for i in rng.permutation(v)[:quota[k]])
    selected=[train[i] for i in ii]
    assert len(selected)==462 and len({r["group"] for r in selected})==462
    g=np.random.default_rng(SALT+1)
    j=np.concatenate([g.permutation(len(selected)) for _ in range(math.ceil(2000*BATCH/len(selected)))])
    d25=j[:2000*BATCH].astype(np.int32).reshape(2000,BATCH)
    d100=np.load(SCHEDULE,allow_pickle=False)
    assert d100.shape==d25.shape
    for name,records,tape in (("D25",selected,d25),("D100",train,d100)):
        dump(OUT/"manifests"/f"{name}_rows.json",records)
        np.save(OUT/"manifests"/f"{name}_tape.npy",tape,allow_pickle=False)
    dump(OUT/"manifests/validation_rows.json",valid)
    def summary(q):
        return dict(n=len(q),compositions=len({r["composition"] for r in q}),systems=Counter(r["system"] for r in q),
                    labels=len(q),slices=len(q),length=np.percentile([len(r["ids"]) for r in q],[0,25,50,75,100]).tolist(),
                    energy=np.percentile([r["energy"] for r in q],[0,25,50,75,100]).tolist(),
                    nodes=np.percentile([r["nodes"] for r in q],[0,25,50,75,100]).tolist())
    dump(OUT/"manifests/data_budget.json",dict(D25=summary(selected),D100=summary(train),n_val=len(valid),
            strata=len(buckets),energy_cutoffs=energy,length_cutoffs=length,seed=SALT,training_shuffle_seed=SALT+1,
            historical_tape_sha256=sha(SCHEDULE),source_sha256=START_SHA,vocab=len(STOI)))
    dump(OUT/"configs/execution_lock.json",OPTIONS)
    print(summary(selected),summary(train),flush=True)


if __name__=="__main__":
    prepare()
