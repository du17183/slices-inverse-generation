"""Verify exact archival weights, ancestry, no leakage and trainable causal heads."""
from collections import defaultdict
import os
import subprocess

import torch
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

from data45 import *
from mtp45 import Architecture,ce,loss


def historical():
    P43=EXP/"P43_structured_sequence_research"
    P44=EXP/"P44_grammar_aware_event_denoising"
    for root,lock in ((P43,"SHA256SUMS"),(HERE,"config/prereg.sha256")):
        subprocess.run(["sha256sum","--quiet","-c",lock],cwd=root,check=True)
    assert data(P44/"data/verification.json")["status"]=="PASS"
    base=START.parent
    assert sha(START)==START_SHA
    old=data(base/"config.json")
    assert old["arm"]=="M1" and old["task"]=="eform" and old["base_split_sha"]==sha(ROOT/"data/splits/split_manifest_v2.json")
    checks={str(START.relative_to(ROOT)):START_SHA}
    for name,want in LOCK["manifest_sha256"].items():
        path=P27/"data_manifest"/name
        assert sha(path)==want
        checks[str(path.relative_to(ROOT))]=want
    a=csvrows(P26/"reports/P26_dataset_A_manifest.csv")
    # Find actual historical split source, rather than relying only on Group ID.
    old_train=csvrows(ROOT/"data/splits/train.csv")
    assert len(old_train)==1903
    check_txt=lambda q: " ".join(q.split())
    col=next(k for k in old_train[0] if k.lower()=="slices")
    original={check_txt(r[col]) for r in old_train}
    old_groups={r["Group_ID"] for r in a if r["Split"]=="train"}
    assert original=={check_txt(r["SLICES"]) for r in a if r["Split"]=="train"}
    assert not original & {check_txt(r["SLICES"]) for r in a if r["Split"]!="train"}
    by=defaultdict(list)
    for r in a:
        by[r["Composition"]].append(r)
    sm=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    pairs=0
    for items in by.values():
        tr=[r for r in items if r["Split"]=="train"]
        held=[r for r in items if r["Split"] in ("val","test")]
        if tr and held:
            for rr in tr:
                p=Structure.from_str(rr["CIF"],fmt="cif")
                for ss in held:
                    q=Structure.from_str(ss["CIF"],fmt="cif")
                    pairs+=1
                    assert not sm.fit(p,q) and not sm.fit(q,p),(rr["Group_ID"],ss["Group_ID"])
    for f in (base/"config.json",ROOT/"data/splits/train.csv",ROOT/"data/splits/split_manifest_v2.json",
                P26/"reports/P26_dataset_A_manifest.csv",P43/"SHA256SUMS",P44/"data/verification.json",
                ROOT/"experiments/P30_constrained_curriculum/src/sample30.py",
                ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
                ROOT/"experiments/P28_fudge_mbr/src/readout28.py",
                ROOT/"experiments/P17_cross_attention/src/kv.py",
                ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py"):
        checks[str(f.relative_to(ROOT))]=sha(f)
    return checks,len(old_groups),pairs


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    checks,n_history,pairs=historical()
    train=get("A_train")
    val=get("A_val")
    assert len(train)==1847 and len(val)==238
    chosen=sorted(val,key=lambda r:len(r["ids"]))[:3]
    x,y,roles,p,s,swap=batch(chosen)
    ys=aux_targets(y,swap)
    e=aux_targets(y,swap,ea=True)
    for i,row in enumerate(chosen):
        size=len(row["ids"])-1
        for k,yt in ((2,ys[0]),(3,ys[1])):
            assert yt[i,:size-k+1].tolist()==row["ids"][k:]
            assert yt[i,size-k+1:].eq(-100).all()
            assert yt[i].eq(EOS).sum()==1
    assert torch.equal(torch.sort(torch.stack(ys),dim=0).values,torch.sort(torch.stack(e),dim=0).values)
    arch={}
    torch.set_num_threads(1)
    base=Architecture("M0").eval()
    raw=base(x,p,s)
    for arm in ("M1","M2","M3K2","M3","M4"):
        m=Architecture(arm).eval()
        nxt,aux,h=m(x,p,s,aux=True)
        assert torch.equal(nxt,raw)
        c=x.shape[1]//2
        altered=x.clone()
        altered[:,c:]=(altered[:,c:]+2)%len(VOCAB)
        nxt2,aux2,h2=m(altered,p,s,aux=True)
        errs=[float((a[:,:c]-b[:,:c]).abs().max().detach()) for a,b in zip((nxt,h,*aux),(nxt2,h2,*aux2),strict=True)]
        assert max(errs)<=1e-6
        q=[m.base.head.weight,m.base.tok_emb.weight,*[b.attn.query.weight for b in list(m.base.blocks_1)+list(m.base.blocks_2)]]
        vals=None
        if aux:
            a=torch.autograd.grad(ce(nxt,y),q,retain_graph=True)
            f=sum(ce(w,v) for w,v in zip(aux,ys[:len(aux)],strict=True))/len(aux)
            b=torch.autograd.grad(f,q,retain_graph=True)
            flat=lambda g:torch.cat([z.flatten() for z in g])
            af,bf=flat(a),flat(b)
            assert torch.isfinite(bf).all() and torch.linalg.vector_norm(bf)>0
            vals=dict(cos=float(torch.nn.functional.cosine_similarity(af,bf,dim=0)),
                      layer_aux_norms=[float(torch.linalg.vector_norm(x)) for x in b],
                      lambda_norm={str(w):float(torch.linalg.vector_norm(af+w*bf)) for w in (.25,.5,1.)})
        objective,ls=loss(m,x,y,p,s,swap)
        objective.backward()
        norms=[float(torch.linalg.vector_norm(z.grad)) for z in m.extra.parameters() if z.grad is not None]
        assert all(torch.isfinite(z.grad).all() for z in m.parameters() if z.grad is not None)
        assert not norms or max(norms)>0
        n=sum(z.numel() for z in m.parameters())
        arch[arm]=dict(params=n,extra=n-51370496,causality_max=max(errs),identity=True,diagnosis=vals,extra_grad_norms=norms)
        del m
    ro=roster()
    assert len(ro)==300
    pairs45=sum(len(x["swap"]) for x in train)
    dump(D/"roster.json",ro)
    dump(D/"source_lock.json",checks)
    dump(D/"preflight.json",dict(status="PASS",start_sha=START_SHA,ancestral_train=n_history,ancestral_cross_split_pairs=pairs,
                    target_split=[len(train),len(val),238],event_aligned_swap_positions_train=pairs45,results=arch))
    print("CPU preflight passed",pairs,{k:v["params"] for k,v in arch.items()},flush=True)

if __name__=="__main__":
    main()
