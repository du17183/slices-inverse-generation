"""CPU-only strict frozen teacher forcing on existing inputs. No sampler is imported or called."""
import fcntl
import os
import time
import socket

import numpy as np
import torch

from arch46 import Replica

from io27 import SYSTEMS, VOCAB, EOS
from model27 import read_weight
from common55 import ARMS,DATA,ROOT,SEEDS,cell,dump,iterrows,load,sha

THREADS=16
BATCH=32
WIDTH=len(VOCAB)

def tensors(rows):
    maxlen=max(len(r["ids"])-1 for r in rows)
    x=torch.tensor([r["ids"][:-1]+[EOS]*(maxlen-len(r["ids"])+1) for r in rows],dtype=torch.long)
    p=torch.tensor([[r["energy"]] for r in rows],dtype=torch.float32)
    s=torch.eye(7)[[SYSTEMS.index(r["system"]) for r in rows]]
    return x,p,s

def selected_rows(src):
    return list(iterrows(DATA/f"{src}_manifest.jsonl.gz"))

def open_tape(f,positions):
    target=f.with_name(f.name+".partial")
    if f.exists() or target.exists():
        raise FileExistsError(f)
    return np.lib.format.open_memmap(target,mode="w+",dtype=np.float32,shape=(int(positions),WIDTH))

@torch.inference_mode()
def one_forward(model,rows,prefix,aux=False):
    begin=time.perf_counter()
    length=np.asarray([len(q["ids"])-1 for q in rows])
    offsets=np.r_[0,np.cumsum(length)]
    out={}
    for k in ("H1","H2") if aux else ("H1",):
        filename=DATA/f"{prefix}_{k}_logits.npy"
        out[k]=(filename,open_tape(filename,offsets[-1]))
    ids=sorted(range(len(length)),key=lambda i:(length[i],i))
    for b in range(0,len(ids),BATCH):
        take=ids[b:b+BATCH]
        x,p,s=tensors([rows[i] for i in take])
        pred=model(x,p,s,aux=aux)
        arrays=dict(H1=pred[0] if aux else pred)
        if aux:
            future,=pred[1]
            arrays["H2"]=future
        for k,logits in arrays.items():
            assert logits.dtype==torch.float32 and torch.isfinite(logits).all()
            z=logits.numpy()
            for j,i in enumerate(take):
                out[k][1][offsets[i]:offsets[i+1]]=z[j,:length[i]]
    for _,(path,tape) in out.items():
        tape.flush()
        path.with_name(path.name+".partial").replace(path)
    sec=time.perf_counter()-begin
    print(prefix,len(rows),int(offsets[-1]),"s",round(sec,2),flush=True)
    return dict(prefix=prefix,rows=len(rows),steps=int(offsets[-1]),seconds=sec,aux=aux,dtype="float32")

@torch.inference_mode()
def causal(model,examples,aux=False):
    result=[]
    for r in examples:
        x,p,s=tensors([r])
        c=max(4,len(r["ids"])//2)
        new=x.clone()
        new[:,c:]=(new[:,c:]+31)%WIDTH
        a=model(x,p,s,aux=aux)
        b=model(new,p,s,aux=aux)
        tests=[(a[0],b[0]),(a[1][0],b[1][0])] if aux else [(a,b)]
        errs=[float((l[:,:c]-r[:,:c]).abs().max()) for l,r in tests]
        assert max(errs)<1.e-5,(r["group"],errs)
        result.append(dict(group=r["group"],fixed_positions=c,max_abs=errs))
    return result

def make_model(seed,arm,path):
    m=Replica(arm,seed).eval()
    if path is not None:
        m.load_state_dict(read_weight(path),strict=True)
    m.requires_grad_(False)
    assert not any(x.training for x in m.modules())
    assert all(not value.requires_grad and value.device.type=="cpu" and value.dtype==torch.float32 for value in m.parameters())
    return m

def main(scope):
    assert socket.gethostname()=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(550042)
    torch.set_float32_matmul_precision("highest")
    train=selected_rows("A_train")
    val=selected_rows("A_val")
    records=load(DATA/"historical_audit.json")
    chosen=sorted(val,key=lambda d:d["group"])[::19][:12]
    if scope=="M0":
        m=make_model(42,"M0",None)
        sources=(("A_train",train),("A_val",val))
        report=[one_forward(m,rows,f"M0_{name}") for name,rows in sources]
        dump(DATA/"forward_M0.json",dict(mode="CPU eval no training or RNG sampling",records=report,causal=causal(m,chosen)))
        return
    seed=int(scope)
    assert seed in SEEDS
    rollout=selected_rows(f"rollout_{seed}")
    coverage=[]
    checks={}
    for arm in ARMS:
        w=records["weights"][scope][arm]
        path=ROOT/w["model_path"]
        assert sha(path)==w["model_sha"]
        m=make_model(seed,arm,path)
        checks[arm]=causal(m,chosen,aux=arm=="M3")
        for name,rows in (("A_train",train),("A_val",val),("rollout",rollout)):
            coverage.append(one_forward(m,rows,f"{seed}_{arm}_{name}",aux=arm=="M3"))
        del m
    dump(DATA/f"forward_{seed}.json",dict(host=socket.gethostname(),mode="CPU FP32 inference_mode",
        physical_gpu=None,gpu_hours=0,threads=THREADS,records=coverage,causal=checks))

if __name__=="__main__":
    import sys
    scope=sys.argv[1]
    with (DATA/f"forward_{scope}.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(scope,"already running",flush=True)
        else:
            if not (DATA/f"forward_{scope}.json").exists():
                main(scope)
            else:
                print(scope,"already sealed",flush=True)
