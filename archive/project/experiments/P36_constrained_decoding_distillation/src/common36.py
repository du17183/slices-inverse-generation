"""Shared P36 identities, seeded cohorts and finite FP32 distribution contracts."""
from pathlib import Path
import hashlib
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from io28 import BOS,EOS,WINDOW,VOCAB,STOI,P26,P27,P17,ROOT,read,rows,dump,digest,csv_out
from core import SYSTEMS

HERE=Path(__file__).resolve().parents[1]
PLAN=read(HERE/"config/design.json")
DATA=HERE/"data"
RUN=HERE/"runs"
CFG=PLAN["temperature_sampling"],PLAN["top_k"],PLAN["top_p"]
SEED=PLAN["model_seed"]


def rng_seed(*parts):
    data=repr((PLAN["rng"],*parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4],"big")%2147483000


def native(split):
    manifest=P27/"data_manifest"/f"A_{split}.csv"
    locked=read(manifest.parent/"data_lock.json")
    if digest(manifest) not in str(locked):
        raise ValueError("P27 source SHA mismatch")
    out=[]
    for r in rows(manifest):
        value=float(r["Energy"])
        ids=[STOI[w] for w in r["SLICES"].split(" ")]+[EOS]
        if not math.isfinite(value) or r["Crystal_System"] not in SYSTEMS or len(ids)>WINDOW or EOS in ids[:-1]:
            raise ValueError(f"Invalid supervised row {r['Group_ID']}")
        out.append(dict(group=r["Group_ID"],sample_id=r["Group_ID"],target=value,
                        system=r["Crystal_System"],ids=ids,cif_sha=r["CIF_SHA256"]))
    return out


def group_cohort(data, count, split):
    bins=defaultdict(list)
    sorted_data=sorted(data,key=lambda r: (r["target"],r["group"]))
    cuts=np.quantile([r["target"] for r in sorted_data],[.25,.5,.75])
    for row in sorted_data:
        bins[row["system"],int(np.searchsorted(cuts,row["target"]))].append(row)
    # Proportional deterministic selection across crystal-system and formation-energy bands.
    r=np.random.default_rng(rng_seed("cohort",split))
    credit=[(len(z)*count/len(data),key) for key,z in bins.items()]
    allot={k:int(n) for n,k in credit}
    for _,key in sorted(credit,key=lambda s: (-(s[0]%1),s[1]))[:count-sum(allot.values())]:
        allot[key]+=1
    groups=[]
    for key in sorted(bins):
        group=bins[key]
        groups.extend(group[i] for i in r.choice(len(group),allot[key],replace=False))
    r.shuffle(groups)
    assert len(groups)==len({x["group"] for x in groups})==count
    return groups


def requests(groups, repeats, label):
    return [dict(candidate_id=i*repeats+j,sample_id=f"{label}:{i:03d}:{j}",condition_id=row["group"],
                 condition={"formation_energy_per_atom":row["target"]},target_system=row["system"],
                 condition_repeat=j,source_cif_sha=row["cif_sha"])
            for i,row in enumerate(groups) for j in range(repeats)]


def prop_syms(records,device):
    prop=torch.tensor([[r["target"]] for r in records],device=device,dtype=torch.float32)
    sym=F.one_hot(torch.tensor([SYSTEMS.index(r["system"]) for r in records],device=device),7).float()
    return prop,sym


def padded(records,device):
    n=max(len(r["ids"]) for r in records)
    y=torch.tensor([r["ids"]+[EOS]*(n-len(r["ids"])) for r in records],device=device)
    valid=torch.arange(n,device=device)[None,:]<torch.tensor([len(r["ids"]) for r in records],device=device)[:,None]
    x=torch.cat((y.new_full((len(y),1),BOS),y[:,:-1]),1)
    return x,y,valid,*prop_syms(records,device)


def constrained_logp(z,legal,T):
    if z.shape!=legal.shape or not legal.any(dim=-1).all() or not z.isfinite().all() or not math.isfinite(T) or T<=0:
        raise ValueError("Invalid teacher logits, support or temperature")
    return F.log_softmax((z.float()/T).masked_fill(~legal,-torch.inf),dim=-1)


def distill(student,teacher_lp,T):
    if student.shape!=teacher_lp.shape or not student.isfinite().all():
        raise ValueError("Invalid student logits")
    q=teacher_lp.exp()
    pl=F.log_softmax(student.float()/T,dim=-1)
    safe_lp=teacher_lp.masked_fill(~torch.isfinite(teacher_lp),0.)
    return T*T*(q*(safe_lp-pl)).sum(dim=-1)
