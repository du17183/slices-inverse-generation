"""Deterministic CPU teacher-forcing on frozen matched prefixes."""
import os
import socket
import sys
import time
import numpy as np
import torch
from inference.locked_entrypoint import load_frozen_inputs
from benchmark import tensor_inputs
from p109io import *

LABELS=("A1","A2","B","N")
BATCH=8

def open_plan(scope):
    protocol=check_protocol()
    manifest=read(M/"pair_lock.json")
    assert protocol==manifest["protocol"]
    asset=manifest["planned"][scope]
    p=HERE/asset["path"]
    assert sha(p)==asset["sha256"]
    for x in manifest["manifest_inputs"]:
        assert sha(x["path"])==x["sha256"]
    if scope=="test":
        pilot=read(D/"pilot_summary.json")
        assert pilot["proceed_to_test"] and pilot["protocol_sha256"]==protocol
        assert sha(D/"pilot_logits.npz")==pilot["logits_sha256"]
    return manifest,read(p)

def main(scope):
    if socket.gethostname().split(".")[0]!="compute-2" or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Frozen science run requires compute-2 CPU")
    if (D/f"{scope}_run.json").exists() or (D/f"{scope}_chunks").exists():raise ValueError("Run directory already exists")
    manifest,plan=open_plan(scope)
    if scope=="pilot":assert len(plan)==256
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(1092026)
    began=time.perf_counter()
    model,g,cfg=load_frozen_inputs()
    load_s=time.perf_counter()-began
    assert not model.training and cfg.checkpoint_sha256==manifest["checkpoint"]["checkpoint_sha256"]
    before=torch.random.get_rng_state().clone()
    eos,bos=g.stoi["<"],g.stoi[">"]
    ordered=sorted(enumerate(plan),key=lambda x:(x[1]["position"],x[1]["group_id"]))
    matrix=np.full((len(ordered),4,len(g.stoi)),np.nan,dtype=np.float32)
    calls=0
    nd=0
    store=D/f"{scope}_chunks"
    store.mkdir()
    batches=[]
    with torch.inference_mode(),torch.autocast("cpu",enabled=False):
        for bit in range(0,len(ordered),BATCH):
            batch=ordered[bit:bit+BATCH]
            indexes,q=zip(*batch)
            indices=np.array(indexes)
            inputs=[dict(condition=x["condition"][0],target_system=x["condition"][1]) for x in q]
            p,s=tensor_inputs(inputs,g,torch.device("cpu"))
            widths=[len(x["A"])+1 for x in q]
            maxi=max(widths)
            if any(x["position"]!=w-1 or len(x["B"])+1!=w or len(x["N"])+1!=w for x,w in zip(q,widths)):
                raise ValueError("Unequal prediction positions")
            positions=torch.tensor(widths)-1
            current=np.zeros((len(q),4,len(g.stoi)),dtype=np.float32)
            order=(0,2,3,1) if bit//BATCH%2==0 else (2,1,0,3)
            started=time.perf_counter()
            for j in order:
                k=LABELS[j][0]
                x=torch.tensor([[bos]+r[k]+[eos]*(maxi-w) for r,w in zip(q,widths)],dtype=torch.long)
                z=model(x,prop=p,sym=s)[0][torch.arange(len(q)),positions]
                if z.dtype!=torch.float32 or not torch.isfinite(z).all() or z.shape!=(len(q),len(g.stoi)):
                    raise ValueError("Non-finite or invalid frozen logits")
                current[:,j]=z.numpy()
                calls+=1
            change=float(np.max(np.abs(current[:,0]-current[:,1])))
            matrix[indices]=current
            sp=store/f"chunk_{bit//BATCH:04d}.npz"
            np.savez_compressed(sp,indices=indices,logits=current)
            batches.append(dict(start=bit,max_width=maxi,seconds=time.perf_counter()-started,
                                max_AA_logit_delta=change,ids=[r["group_id"] for r in q],sha256=sha(sp)))
            nd+=len(q)
            print(scope,nd,"/",len(plan),f"{time.perf_counter()-began:.2f}s",flush=True)
    if not torch.equal(before,torch.random.get_rng_state()):
        raise ValueError("Teacher-forced model unexpectedly consumed the CPU Torch RNG")
    assert np.isfinite(matrix).all()
    path=D/f"{scope}_logits.npz"
    if path.exists():raise ValueError("Existing evidence")
    np.savez_compressed(path,logits=matrix,group_id=np.array([x["group_id"] for x in plan]),arm=np.array(LABELS))
    save(D/f"{scope}_run.json",dict(status="PASS",protocol_sha256=manifest["protocol"],
        checkpoint_sha256=cfg.checkpoint_sha256,vocabulary_sha256=cfg.vocabulary_sha256,c2_sha256=cfg.c2_source_sha256,
        source_sha256=sha(__file__),manifest_sha256=manifest["planned"][scope]["sha256"],logits_sha256=sha(path),
        shape=list(matrix.shape),dtype=str(matrix.dtype),axes=list(LABELS),device="cpu",host=socket.gethostname(),threads=4,
        steps=calls,positions=nd*len(LABELS),cold_load_s=load_s,total_wall_s=time.perf_counter()-began,model_training=False,
        backward_calls=0,optimization_steps=0,generated_requests=0,cpu_rng_unchanged=True,batches=batches))

if __name__=="__main__":main(sys.argv[1])
