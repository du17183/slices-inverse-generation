"""Fit a causal reference-entropy stratum for the randomized matched control."""
import os
import time
import numpy as np
import torch
from arch46 import Replica
from data45 import batch
from resources47 import device
from study47 import DATA, PLAN, WINDOW, atomic_npz, dump, get
from weights47 import read, valid_positions


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    d=device()
    start=time.monotonic()
    model=Replica("M0",42).eval().to(d)
    arrays={}
    for split in ("A_train","A_val"):
        state=read(split)
        rows=get(split)
        order=sorted(range(len(rows)),key=lambda i:len(rows[i]["ids"]))
        out=np.zeros((len(rows),WINDOW),dtype=np.float32)
        for off in range(0,len(rows),PLAN["batch"]):
            ids=order[off:off+PLAN["batch"]]
            x,y,_,p,s,_=batch([rows[i] for i in ids])
            z=torch.log_softmax(model(x.to(d),p.to(d),s.to(d)).float(),-1)
            e=-(z.exp()*z).sum(-1).cpu().numpy()
            out[ids,:e.shape[1]]=e
        eligible=valid_positions(state["length"],WINDOW)&(state["state"][:,:,11]==1)
        assert np.isfinite(out[eligible]).all() and (out[eligible]>=0).all()
        arrays[split]=(out,eligible)
    tr,mask=arrays["A_train"]
    thresholds=np.quantile(tr[mask],[1/3,2/3])
    aux={}
    for split,(values,eligible) in arrays.items():
        b=np.digitize(values,thresholds).astype(np.int8)
        atomic_npz(DATA/f"{split}_causal_difficulty.npz",entropy=values,bin=b,eligible=eligible,
                   train_thresholds=thresholds)
        from scipy.stats import spearmanr
        with np.load(DATA/f"{split}_observations.npz",allow_pickle=False) as f:
            aux[split]=float(spearmanr(f["r"][eligible],values[eligible]).statistic)
    dump(DATA/"difficulty_receipt.json",dict(status="PASS",device=str(d),cutoffs=thresholds.tolist(),
                spearman_r_entropy=aux,seconds=time.monotonic()-start,
                use="A4 only. H1 entropy at unchanged causal prefix, no true token NLL used for weight."))
    print("P47 causal difficulty bins",thresholds,aux,flush=True)


if __name__=="__main__":
    main()
