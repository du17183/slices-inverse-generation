"""AdaMTP reference entropy calibration on the frozen training rows only."""
from pathlib import Path
import time
import numpy as np
import torch

from architecture86 import build
from core86 import OUT,SEED,dump,read,sha
from data45 import batch,START_SHA
import core82
import trainx

def assign(ent):
    deltas=np.concatenate([np.diff(e) for e in ent])
    cuts=(sum(len(e) for e in ent)/3-len(ent))/len(deltas)
    tau=float(np.quantile(deltas,np.clip(1-cuts,0,1)))
    matrix=np.zeros((len(ent),415),dtype=np.uint8)
    group_count=0
    for i,a in enumerate(ent):
        edges=np.r_[0,np.nonzero(np.diff(a)>tau)[0]+1,len(a)]
        group_count+=len(edges)-1
        for q,(start,end) in enumerate(zip(edges[:-1],edges[1:],strict=True)):
            if end-start>1:
                matrix[i,start:end-1]=np.minimum(3,np.arange(end-start-1,0,-1))
            if end>start and q+2<len(edges):
                matrix[i,end-1]=min(3,edges[q+2]-end)
    avg=sum(len(e) for e in ent)/group_count
    return matrix,tau,avg

@torch.inference_mode()
def main():
    trainx.OUT=OUT
    trainx.bind()
    trainx.sample_gpu("adam_entropy:start")
    rows=core82.rows(20000)
    m=build("MLE").base.cuda().eval()
    torch.set_num_threads(1)
    ent=[]
    begin=time.monotonic()
    for i in range(0,len(rows),64):
        trainx.budget()
        x,y,_,p,s,_=batch(rows[i:i+64])
        h=m(x.cuda(),prop=p.cuda(),sym=s.cuda())[0].float().log_softmax(-1)
        e=(-(h*h.exp()).sum(-1)).cpu().numpy()
        ent.extend(v[:int(n)] for v,n in zip(e,y.ne(-100).sum(1),strict=True))
        if i%2048==0:
            print("entropy",i,flush=True)
    m,threshold,avg=assign(ent)
    d=OUT/"manifests"
    p=d/"adam_depths.npy"
    temp=d/"adam_depths.partial"
    with temp.open("wb") as f:
        np.save(f,m,allow_pickle=False)
    temp.replace(p)
    inputs=read(d/"input_identity.json")
    dump(d/"adam_entropy.json",dict(threshold=threshold,observed_average_group_size=avg,goal=3,input_D20000=inputs["D20000_sha256"],
        frozen_sha=START_SHA,train_seed=SEED,depth_sha256=sha(p),wall_s=time.monotonic()-begin,
        counts=np.bincount(m.ravel()).tolist(),actual_model_forwards=(len(rows)+63)//64))
    trainx.sample_gpu("adam_entropy:end")
if __name__=="__main__":
    main()
