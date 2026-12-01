"""Cache CPU M1 sequence embeddings and a fixed-condition readout contract."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import time

import numpy as np
import torch
from model import MatterGPT,MatterGPTConfig

from common import HERE,ROOT,M1,VOCAB,digest,load,read_lines,write

MODEL=None
INPUT=None
STOI=None


def head_input(_module,inputs):
    global INPUT
    INPUT=inputs[0]


def init():
    global MODEL,STOI
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(2)
    STOI=load(VOCAB)["stoi"]
    conf=load(ROOT/"experiments/baseline_joint_seed42/config.yaml")["params"]
    assert conf["num_props"]==2
    assert conf["block_size"]==415 and conf["vocab_size"]==183
    MODEL=MatterGPT(MatterGPTConfig(**conf)).eval()
    assert not MODEL.uses_flash_attn
    MODEL.load_state_dict(torch.load(M1/"model.pt",map_location="cpu",weights_only=True),strict=True)
    MODEL.requires_grad_(False)
    MODEL.head.register_forward_pre_hook(head_input)


def collate(terms):
    rows=[]
    lengths=[]
    end=[]
    for terms_i in terms:
        ids=[STOI[">"],*(STOI[t] for t in terms_i)]
        append_eos=len(ids)<MODEL.block_size
        lengths.append(len(terms_i))
        end.append(append_eos)
        if append_eos:
            ids.append(STOI["<"])
        rows.append(ids)
    n=max(map(len,rows))
    return (torch.tensor([r+[STOI["<"]]*(n-len(r)) for r in rows]),
            np.asarray(lengths),np.asarray(end))


@torch.inference_mode()
def extract(batch):
    global INPUT
    ids,length,end=collate([row["slices"].split(" ") for row in batch])
    b=len(batch)
    prop=torch.tensor([[-1.,2.]],dtype=torch.float32).repeat(b,1)
    sym=torch.zeros((b,7),dtype=torch.float32)
    sym[:,6]=1
    INPUT=None
    MODEL(ids,prop=prop,sym=sym)
    assert INPUT.shape==(b,ids.shape[1]+1,512)
    h=INPUT[:,1:]
    avg=torch.stack([h[i,1:n+1].mean(0) for i,n in enumerate(length)])
    edges=torch.stack([h[i,n+1] if end[i] else torch.zeros_like(h[i,0]) for i,n in enumerate(length)])
    assert torch.isfinite(avg).all() and torch.isfinite(edges).all() and not torch.cuda.is_initialized()
    return avg.numpy(),edges.numpy(),end


@torch.inference_mode()
def batch_contract(rows):
    means,ends,mask=extract(rows)
    error=0.
    for i,row in enumerate(rows):
        solo,seos,ok=extract([row])
        assert ok[0]==mask[i]
        error=max(error,float(np.max(np.abs(means[i]-solo[0]))),float(np.max(np.abs(ends[i]-seos[0]))))
    assert error<=5e-5,error
    return error


def job(chunk):
    index,items=chunk
    result=[extract(items[i:i+8]) for i in range(0,len(items),8)]
    path=HERE/"data/embeddings"/f"{index:03d}.npz"
    with path.open("xb") as fd:
        np.savez_compressed(fd,group=np.asarray([r["group"] for r in items]),
                           view_id=np.asarray([r["view_id"] for r in items]),
                           mean=np.concatenate([i[0] for i in result]),
                           eos=np.concatenate([i[1] for i in result]),
                           eos_ok=np.concatenate([i[2] for i in result]))
    return dict(path=str(path.relative_to(HERE)),views=len(items),sha256=digest(path))


def main():
    x=[v for g in read_lines("data/encoding.jsonl") for v in g["views"]
       if v["official"] and v["fixed_vocab"] and v["window415"] and v["graph_ok"] and v["witness"]]
    x.sort(key=lambda v:(v["tokens"],v["group"],v["view_id"]))
    sha=digest(M1/"model.pt")
    assert sha==load(M1/"training.json")["weight_sha"]
    (HERE/"data/embeddings").mkdir()
    start=time.monotonic()
    jobs=list(enumerate([x[i:i+128] for i in range(0,len(x),128)]))
    with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        error=pool.submit(batch_contract,[x[0],x[len(x)//2],x[-1]]).result()
        files=[]
        for i,info in enumerate(pool.map(job,jobs),1):
            files.append(info)
            if i%10==0 or i==len(jobs):
                print(f"embedding {i}/{len(jobs)} shards {time.monotonic()-start:.1f}s",flush=True)
    write("data/embedding_manifest.json",dict(checkpoint_path=str((M1/"model.pt").relative_to(ROOT)),
        checkpoint_sha256=sha,source_config_sha=digest(ROOT/"experiments/baseline_joint_seed42/config.yaml"),
        vocabulary_sha=digest(VOCAB),strict_load=True,views=len(x),batch_vs_single_max_abs=error,
        fixed_prop=[-1.,2.],fixed_external_system="cubic",seconds=time.monotonic()-start,
        mean="valid body only",eos_requires_length_max=413,files=files))


if __name__=="__main__":
    main()
