"""Audit raw and standardized checkpoints and retain an independent CPU contract."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from cache33 import BlockCache
from core40 import *
from readout28 import decode_completion


def identities():
    authority=read(BASE/"provenance.json")
    hist=read(P38/"data/historical_lock.json")
    assert digest(BASE/"baseline.pt")==authority["weight_sha256"]==hist["checkpoints"]["baseline_eform_seed42"]["sha256"]
    p27=read(INPUTS/"data_lock.json")
    for f in ("A_train.csv","A_val.csv"):
        assert digest(INPUTS/f)==p27["manifest_sha256"][f]
    archive_key=str(SECOND.relative_to(P27))
    lines=[line.split(maxsplit=1) for line in (P27/"SHA256SUMS").read_text().splitlines()]
    p27w=next(h for h,p in lines if p.removeprefix("./")==archive_key)
    assert digest(SECOND)==p27w
    pr=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
    files=[BASE/"config.yaml",BASE/"vocab.json",BASE/"provenance.json",ROOT/"data/splits/train.csv",
           ROOT/"scripts/baseline.py",ROOT/"scripts/evaluate.py",ROOT/"scripts/property_proxy.py",
           pr/"model.py",pr/"dataset.py",pr/"train.py",pr/"generate.py",INPUTS/"A_train.csv",INPUTS/"A_val.csv",
           INPUTS/"data_lock.json",P27/"src/model27.py",P27/"src/train27.py",P27/"runs/42/T0/training.json",
           P28/"data/predictor_validation_rows.csv",P28/"data/proxy_P0_receipt.json",P28/"data/P1.joblib",
           P26/"reports/P26_dataset_A_manifest.csv",P26/"reports/P26_data_provenance.md",
           P38/"data/geometry_train.npz",*sorted((ROOT/"runtime/cache/slices_nequip").glob("*.pth"))]
    val={str(f.relative_to(ROOT)):digest(f) for f in files}
    pa=read(P28/"data/proxy_P0_receipt.json")
    assert all(digest(ROOT/f)==sha for f,sha in pa["sources"].items())
    for f,sha in hist["frozen_sources"].items():
        assert digest(ROOT/f)==sha
    val.update(hist["frozen_sources"])
    stem=read(BASE/"vocab.json")
    assert stem["stoi"]==STOI
    dump(DATA/"frozen_inputs.json",dict(shas=val,checkpoints={
        "raw":dict(path=str((BASE/"baseline.pt").relative_to(ROOT)),sha256=authority["weight_sha256"],used_for="primary",train=1903),
        "standardized":dict(path=str(SECOND.relative_to(ROOT)),sha256=p27w,used_for="teacher forced robustness",train=1847)}))


def main():
    identities()
    n17=vocab_read_csv(ROOT/"data/splits/train.csv")
    n27=vocab_read_csv(INPUTS/"A_train.csv")
    nval=vocab_read_csv(INPUTS/"A_val.csv")
    y=np.asarray([float(r["formation_energy_per_atom"]) for r in n17])
    yy=np.asarray([float(r["Energy"]) for r in n27])
    assert len(y)==1903 and len(yy)==1847 and len(nval)==238
    assert all(np.isfinite(v).all() for v in (y,yy))
    stats=read(INPUTS/"data_lock.json")["normalization"]
    assert np.isclose(yy.mean(),stats["mean"]) and np.isclose(yy.std(),stats["sd"])
    support={}
    for name,levels in (("raw",y),("standardized",yy)):
        qq=np.quantile(levels,np.array([1,5,10,25,50,75,90,95,99])/100)
        support[name]=dict(n=len(levels),minimum=float(np.min(levels)),maximum=float(np.max(levels)),
            mean=float(levels.mean()),sd=float(levels.std()),quantiles=qq.tolist())
        counts={lab:int((np.abs(levels-v)<=.175).sum()) for lab,v in VALUES.items()}
        within={lab:v>=qq[0] and v<=qq[-1] and counts[lab]>=35 for lab,v in VALUES.items()}
        assert all(within.values()),counts
        support[name].update(target_counts_halfwidth_0175=counts,target_pass=within,zero_label_count=int((levels==0).sum()))
    vals=np.array([float(r["Energy"]) for r in nval])
    chosen=[]
    order=np.argsort(vals,kind="stable")
    bands=np.array_split(order,8)
    for k,idx in enumerate(bands):
        idx=sorted(map(int,idx),key=lambda j:seed_for("val",nval[j]["Group_ID"]))[:8]
        chosen.extend(dict(**nval[i],rank_bin=k) for i in idx)
    assert len(chosen)==len({r["Group_ID"] for r in chosen})==64
    p={"targets":VALUES,"raw_mean":support["raw"]["mean"],"standardized_stats":stats,"validation":chosen,
       "upper_and_lower":sorted(VALUES,key=VALUES.get)[::len(VALUES)-1],"support":support}
    dump(DATA/"input_design.json",p)
    rng=[dict(request_id=f"P40:req:{i:03d}",index=i,seed=seed_for("generation",i),target_system=SYMS[i%7],
              random_block=i//7) for i in range(128)]
    assert len({r["seed"] for r in rng})==128
    dump(DATA/"request_design.json",rng)
    torch.set_num_threads(1)
    m=net_weights("raw","cpu")
    ids=[[BOS]+[STOI[w] for w in row["SLICES"].split()][:63] for row in chosen[:2]]
    n=min(map(len,ids))
    x=torch.tensor([r[:n] for r in ids])
    y=torch.tensor([[-2.],[-1.5]])
    c=torch.tensor([[-.5],[-1.]])
    s=torch.eye(7)[:2]
    trace=[]
    handle=m.blocks_2[-1].register_forward_hook(lambda layer,args,out:trace.append(out[0].clone()))
    z1=m(x,prop=y,sym=s)[0]
    z2=m(x,prop=c,sym=s)[0]
    handle.remove()
    assert torch.equal(trace[0],trace[1])
    assert float((z1-z2).abs().max())>1e-3
    xbad=x.clone()
    xbad[:,-1]=(xbad[:,-1]+1)%N
    assert (z1[:,:-1]-m(xbad,prop=y,sym=s)[0][:,:-1]).abs().max()<1e-6
    cv=BlockCache(m,y,s)
    z=cv.verify(x.tolist())
    cv.settle([n,n])
    max_cache=float((z-z1).abs().max())
    assert max_cache<3e-5
    # w c+b == (w*s) ((c-mu)/s)+b+w*mu; raw weights stay read-only.
    w=m.prop_nn.weight.clone()
    b=m.prop_nn.bias.clone()
    mu=stats["mean"]
    sd=stats["sd"]
    hh=m.prop_nn.register_forward_hook(lambda layer,args,out:linear(args[0],w*sd,b+w[:,0]*mu))
    modified=m(x,prop=(y-mu)/sd,sym=s)[0]
    hh.remove()
    affine_diff=float((modified-z1).abs().max())
    assert affine_diff<3e-5
    assert decode_completion([STOI["Na"],EOS]+[STOI["O"]]*(WINDOW-2))[:2]==("Na",1)
    dump(DATA/"cpu_gate.json",dict(status="PASS",validation=len(chosen),symmetry_stream_identity=True,
         cache_max_logit_diff=max_cache,affine_rescale_logit_max_diff=affine_diff,
         prop_only_real_logit_delta=float((z1-z2).abs().max()),cuda=torch.cuda.is_initialized()))
    print("Ready",support,"cache/linear affine",max_cache,affine_diff,flush=True)


if __name__=="__main__":
    main()
