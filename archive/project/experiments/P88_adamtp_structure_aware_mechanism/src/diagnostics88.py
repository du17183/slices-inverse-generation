"""Training-only entropy and held-out prediction diagnostics for the frozen seven-arm pilot."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import subprocess
import sys

import numpy as np

from common88 import *
from masks88 import candidates, role_counts, shifted
from events88 import ROLE

D=ROOT/"manifests"
Q=(.1,.25,.5,.75,.9)

def quantile(x):
    y=x[np.isfinite(x)]
    return dict(n=int(len(y)),mean=float(y.mean(dtype=np.float64)) if len(y) else None,
                percentiles=np.quantile(y,Q).tolist() if len(y) else None)

def entropy_full():
    path=D/"P88_entropy_role_statistics.json"
    if path.exists():
        return
    from data45 import VOCAB
    r=np.load(D/"P88_event_arrays.npz",allow_pickle=False)["roles"]
    cal=np.load(D/"P88_cold_calibration.npz",allow_pickle=False)
    entropy=cal["full_vocab_entropy"]
    depth=np.load(D/"adam_depths.npy",allow_pickle=False)
    assert entropy.shape==depth.shape==r.shape and np.array_equal(np.isfinite(entropy),r>=0)
    summary={}
    dif=np.full(entropy.shape,np.nan,np.float32)
    dif[:,:-1]=np.diff(entropy,axis=1)
    for i,name in enumerate(ROLES):
        valuable=r==i
        if not valuable.any():
            continue
        summary[name]=dict(full_vocabulary_natural_target=quantile(entropy[valuable]),next_minus_current=quantile(dif[valuable]),counts_by_span={})
        for j,span in enumerate((2,3)):
            targets=shifted(r,span)
            valid=targets>=0
            used=(depth>=span)&valid
            natural=np.full(entropy.shape,np.nan,np.float32)
            natural[:,:1-span]=entropy[:,span-1:]
            rec={}
            for k,sel in (("P87_one_step_role",valuable),("P88_auxiliary_target_role",targets==i)):
                group=valid&sel
                keep=used&group
                total=int(group.sum())
                rec[k]=dict(eligible=total,kept=int(keep.sum()),rate=float(keep.sum()/total) if total else None,
                            preceding_prefix_full_entropy_kept=quantile(entropy[keep]),
                            preceding_prefix_full_entropy_excluded=quantile(entropy[group&~used]),
                            natural_target_full_entropy_kept=quantile(natural[keep]),
                            natural_target_full_entropy_excluded=quantile(natural[group&~used]))
            summary[name]["counts_by_span"][str(span)]=rec
    dump(path,dict(rows=len(r),role_summary=summary,threshold=read(D/"adam_entropy.json")["threshold"],
              position_entropy_meaning="H of first-next-token probabilities, not separate entropies from auxiliary heads",
              quantiles=Q))

def legal_entropy():
    output=D/"P88_legal_entropy_statistics.json"
    if output.exists():
        return
    import torch
    from architecture86 import build
    from probability86 import groups, numbers, FEATURES
    import core82
    torch.set_num_threads(4)
    set_rows=core82.rows(20000)
    with (D/"P88_human_readable_event_audit.csv").open() as f:
        indices=[int(q["row"]) for q in csv.DictReader(f)]
    records=[set_rows[i] for i in indices]
    net=build("MLE").base.eval()
    logs=defaultdict(list)
    legal_count=defaultdict(list)
    full_gpu=np.load(D/"P88_cold_calibration.npz",allow_pickle=False)["full_vocab_entropy"]
    gap=0.
    with torch.inference_mode():
        for i,(x,y,p,s,allowed,role,_,_) in enumerate(groups(records)):
            z=numbers(net(x,prop=p,sym=s)[0].float(),allowed,y)
            gpu_rows=full_gpu[indices[8*i:8*i+len(x)],:y.shape[1]]
            ok=y.numpy()>=0
            f=FEATURES.index("entropy")
            assert np.isfinite(z[...,f][ok]).all()
            gap=max(gap,float(np.max(abs(gpu_rows[ok]-z[...,f][ok]))))
            n_legal=allowed.sum(-1).numpy()
            for a,name in enumerate(ROLES):
                sel=role==a
                logs[name].append(z[sel])
                legal_count[name].append(n_legal[sel])
    ans={}
    for name,array in logs.items():
        stats=np.concatenate(array)
        if not len(stats):
            continue
        support=np.concatenate(legal_count[name])
        ans[name]=dict(n=len(stats),n_empty=int((support==0).sum()),n_single=int((support==1).sum()),
                       n_multiple=int((support>1).sum()),
                       **{f:quantile(stats[:,FEATURES.index(f)]) for f in ("entropy","legal_entropy","legal_mass")},
                       legal_entropy_multi=quantile(stats[:,FEATURES.index("legal_entropy")][support>1]))
    output_raw=D/"P88_legal_entropy_by_token.npz"
    with output_raw.open("wb") as f:
        np.savez_compressed(f,**{k:np.concatenate(v) for k,v in logs.items()})
    dump(output,dict(rows=len(records),training_only=True,temperature=1.,group_ids=[r["group"] for r in records],
                     cpu_gpu_max_abs_full_entropy=gap,feature_order=FEATURES,roles=ans,quantiles=Q))

def predict_one(arm):
    """Exact triplet rate on a teacher-forced held-out corpus."""
    import torch
    from architecture86 import build
    from data45 import START_SHA,batch
    from torch.nn import functional as F
    from train88 import target_tensor
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    cases=core86.manifest("test")
    case=read(D/"test_owners.json")[arm]
    config=cases[case]
    expected=read(D/"input_identity.json")
    f=Path(expected["validation_path"])
    assert sha(f)==expected["validation_sha256"]
    rows=read(f)
    net=build("AdaMTP" if arm in ARMS[2:] else arm).eval() if config["method"]!="Frozen" else build("MLE").eval()
    if config["method"]!="Frozen":
        obj=torch.load(config["path"],map_location="cpu",weights_only=True)
        assert sha(Path(config["path"]))==config["sha256"] and (obj["arm"],obj["seed"],obj["source_sha256"])==(arm,SEED,START_SHA)
        net.load_state_dict(obj["model"],strict=True)
    sums=np.zeros((len(ROLES),3),dtype=np.float64)
    aux=np.zeros((2,len(ROLES),3),dtype=np.float64)
    edge_flags=[]
    aux_flags=[]
    with torch.inference_mode():
        for i in range(0,len(rows),8):
            x,y,r,p,s,_=batch(rows[i:i+8])
            z=net.base(x,prop=p,sym=s)[0].float()
            win=z.argmax(-1).eq(y)
            loss=F.cross_entropy(z.transpose(1,2),y,reduction="none",ignore_index=-100)
            edge=(r==ROLE["U"]).nonzero(as_tuple=True)
            assert torch.all(r[edge[0],edge[1]+1]==ROLE["V"]) and torch.all(r[edge[0],edge[1]+2]==ROLE["PERIOD"])
            edge_flags.extend((win[edge]&win[edge[0],edge[1]+1]&win[edge[0],edge[1]+2]).numpy().tolist())
            for j in range(len(ROLES)):
                mask=r==j
                sums[j]+=(int(mask.sum()),float(loss[mask].double().sum()),int(win[mask].sum()))
            if config["method"]!="Frozen" and arm!="MLE":
                _,heads,h=net(x,p,s,aux=arm=="K2",return_hidden=True)
                heads=heads if arm=="K2" else tuple(a(h) for a in net.extra)
                reachable=torch.zeros_like(y,dtype=torch.bool)
                for k,head in enumerate(heads):
                    t=target_tensor(y,2+k)
                    role=target_tensor(r,2+k)
                    good=head.argmax(-1).eq(t)&t.ge(0)
                    reachable[:,k+1:] |= good[:,:-k-1]
                    source=F.cross_entropy(head.float().transpose(1,2),t,reduction="none",ignore_index=-100)
                    for j in range(len(ROLES)):
                        mask=role==j
                        aux[k,j]+=(int(mask.sum()),float(source[mask].double().sum()),int(good[mask].sum()))
                aux_flags.extend((reachable[edge]&reachable[edge[0],edge[1]+1]&reachable[edge[0],edge[1]+2]).numpy().tolist())
    summarize=lambda vals:{role:dict(n=int(a),nll=float(b/a) if a else None,accuracy=float(c/a) if a else None)
         for role,(a,b,c) in zip(["ALL",*ROLES],np.vstack((vals.sum(0),vals)),strict=True)}
    dest=D/f"P88_heldout_{arm}.json"
    dump(dest,dict(arm=arm,case=case,step=config["step"],sha256=config["sha256"],structures=len(rows),training_seed=SEED,
           ntp=summarize(sums),auxiliary={str(k+2):summarize(z) for k,z in enumerate(aux) if z.sum()>0},
           complete_teacher_forced_ntp_edges=sum(edge_flags),n_edges=len(edge_flags),
           complete_auxiliary_edges=sum(aux_flags) if aux_flags else None,auxiliary_edges=len(aux_flags)))
    print("HELDOUT",arm,config["step"],sum(edge_flags),len(edge_flags),flush=True)

def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    bind_core()
    if len(sys.argv)>1:
        if sys.argv[1]=="historical":
            entropy_full()
            legal_entropy()
        else:
            predict_one(sys.argv[1])
        return
    entropy_full()
    legal_entropy()
    roster=read(D/"test_owners.json")
    pending=[a for a in roster if not (D/f"P88_heldout_{a}.json").exists()]
    def child(a):
        with (ROOT/"logs"/f"heldout_{a}.log").open("a") as f:
            subprocess.run([sys.executable,__file__,a],check=True,stdout=f,stderr=subprocess.STDOUT)
        return read(D/f"P88_heldout_{a}.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(child,pending))
    dump(D/"P88_heldout_prediction_statistics.json",{a:read(D/f"P88_heldout_{a}.json") for a in roster})

if __name__=="__main__":
    run()
