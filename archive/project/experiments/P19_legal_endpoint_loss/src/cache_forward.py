"""Strict CPU inference on P17 M1. Capture inputs of the real LM head."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import sys
import time

import numpy as np
import torch

from p19_common import HERE,M1,PLAN,ROOT,SYSTEMS,UPSTREAM,WINDOW,codebook,dump,load_split,read,sha

sys.path.append(str(UPSTREAM))
from model import MatterGPT, MatterGPTConfig

MODEL=None
SOURCE=None
ENDPOINTS=None
STOI=None
CAPTURE=None


def receive(_module,inputs):
    global CAPTURE
    assert CAPTURE is None and len(inputs)==1
    CAPTURE=inputs[0].detach()


def init():
    global MODEL,SOURCE,ENDPOINTS,STOI
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(PLAN["cpu_cache_threads"])
    STOI=codebook()
    SOURCE=load_split()
    selections=read(HERE/"configs/panels.json")
    chosen=set().union(*map(set,selections.values()))
    ENDPOINTS=defaultdict(dict)
    with gzip.open(HERE/"data/full_endpoint_metadata.jsonl.gz","rt") as f:
        for line in f:
            row=json.loads(line)
            if row["group"] in chosen:
                ENDPOINTS[row["group"]][row["t"]]=row
    config=read(ROOT/"experiments/baseline_joint_seed42/config.yaml")["params"]
    c=read(M1/"training.json")
    assert sha(M1/"model.pt")==c["weight_sha"]
    MODEL=MatterGPT(MatterGPTConfig(**config)).eval()
    MODEL.load_state_dict(torch.load(M1/"model.pt",map_location="cpu",weights_only=True),strict=True)
    MODEL.requires_grad_(False)
    assert MODEL.head.bias is None and len(MODEL.head.weight)==len(STOI)
    assert MODEL.head.weight is not MODEL.tok_emb.weight
    assert MODEL.head.weight.data_ptr()!=MODEL.tok_emb.weight.data_ptr()
    MODEL.head.register_forward_pre_hook(receive)


def tensor_batch(groups):
    content=[]
    props=[]
    systems=[]
    masks=np.zeros((len(groups),WINDOW),dtype=np.uint32)
    roles=np.zeros((len(groups),WINDOW),dtype=np.uint8)
    for i,k in enumerate(groups):
        row=SOURCE[k]
        z=[STOI[">"]]+[STOI[x] for x in row["words"]]
        z.extend([STOI["<"]]*(WINDOW+1-len(z)))
        assert len(z)==WINDOW+1
        for t,r in ENDPOINTS[k].items():
            assert z[t+1]==r["gold_id"]
            masks[i,t]=r["mask_bits"]
            roles[i,t]=r["role"]
        content.append(z)
        props.append(row["condition"])
        systems.append(SYSTEMS.index(row["crystal_system"]))
    ids=torch.tensor(content,dtype=torch.long)
    return ids[:,:-1].contiguous(),ids[:,1:].contiguous(),torch.tensor(props,dtype=torch.float32),torch.eye(7)[systems],masks,roles


@torch.inference_mode()
def run(job):
    global CAPTURE
    name,shard,groups=job
    hidden=[]
    logits=[]
    labels=[]
    masks=[]
    roles=[]
    max_error=0.
    started=time.monotonic()
    for i in range(0,len(groups),4):
        x,y,p,s,bits,role=tensor_batch(groups[i:i+4])
        CAPTURE=None
        z=MODEL(x,prop=p,sym=s)[0]
        assert CAPTURE is not None and CAPTURE.shape==(len(x),416,512)
        h=CAPTURE[:,1:,:].contiguous()
        expected=torch.nn.functional.linear(h,MODEL.head.weight)
        error=(expected-z).abs().max().item()
        assert error<=3.e-5 and torch.isfinite(z).all() and torch.isfinite(h).all()
        max_error=max(max_error,error)
        hidden.append(h.numpy())
        logits.append(z.contiguous().numpy())
        labels.append(y.numpy())
        masks.append(bits)
        roles.append(role)
        CAPTURE=None
    assert not torch.cuda.is_initialized()
    outf=HERE/"data/cache"/f"{name}_{shard:02d}.npz"
    scratch=outf.with_suffix(".partial")
    with scratch.open("xb") as f:
        np.savez(f,groups=np.array(groups),hidden=np.concatenate(hidden),logits=np.concatenate(logits),
                 gold=np.concatenate(labels),mask_bits=np.concatenate(masks),roles=np.concatenate(roles))
    scratch.rename(outf)
    return dict(partition=name,shard=shard,groups=len(groups),seconds=time.monotonic()-started,
                error_max=max_error,path=str(outf.relative_to(HERE)),bytes=outf.stat().st_size,sha=sha(outf))


if __name__=="__main__":
    assert not torch.cuda.is_initialized()
    assert not read(HERE/"data/set_audit.json")["errors"]
    groups=read(HERE/"configs/panels.json")
    (HERE/"data/cache").mkdir()
    jobs=[]
    n=PLAN["cache_shards_per_partition"]
    for name,items in groups.items():
        controls=[(name,i,items[i::n]) for i in range(n)]
        jobs.extend(controls)
    receipts=[]
    with ProcessPoolExecutor(max_workers=PLAN["cpu_cache_workers"],initializer=init) as pool:
        for result in pool.map(run,jobs):
            receipts.append(result)
            print(result,flush=True)
    files=sum(r["groups"] for r in receipts)
    assert files==750
    dump("data/cache_manifest.json",dict(source=str((M1/"model.pt").relative_to(ROOT)),
        sha=read(M1/"training.json")["weight_sha"],strict_load=True,tied=False,bias=False,files=receipts,groups=files,
        endpoints_graph_source="full_endpoint_metadata.jsonl.gz joined by Crystal Group ID and t",
        hook="head input, skip original condition prefix",max_logit_error=max(r["error_max"] for r in receipts)))
