"""The pinned MatterGPT CPU model and native teacher-forcing tensors."""
import hashlib
import os

import torch
from model import MatterGPT,MatterGPTConfig

from common import ROOT,SYSTEMS,WINDOW,baseline,load,model_path,sha,vocab

STOI=vocab()


def setup(threads):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(threads)


def build(task,seed,checkpoint):
    raw=baseline(task,seed)
    cfg=load(raw/"config.yaml")["params"]
    assert load(raw/"vocab.json")["stoi"]==STOI
    if checkpoint=="M1":
        f=model_path(task,seed)
        file=f/"model.pt"
        published=load(f/"training.json")["weight_sha"]
    elif checkpoint=="M0":
        file=raw/"baseline.pt"
        published=load(raw/"provenance.json")["weight_sha256"]
    else:
        raise ValueError(checkpoint)
    assert sha(file)==published and cfg["block_size"]==WINDOW
    model=MatterGPT(MatterGPTConfig(**cfg)).eval().requires_grad_(False)
    assert not model.uses_flash_attn
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True),strict=True)
    assert model.head.bias is None and model.head.weight.data_ptr()!=model.tok_emb.weight.data_ptr()
    return model,dict(path=str(file.relative_to(ROOT)),sha256=published,model=checkpoint,
                      task=task,seed=seed,conditioning_dim=model.prop_nn.out_features,
                      vocab_size=len(STOI),untied=True,requires_grad_count=0)


def tensors(rows):
    texts=[[STOI[">"],*(STOI[t] for t in r["words"]),STOI["<"]] for r in rows]
    length=torch.as_tensor([len(r)-1 for r in texts],dtype=torch.long)
    width=int(length.max())
    assert width<=WINDOW
    full=torch.as_tensor([row+[STOI["<"]]*(width+1-len(row)) for row in texts],dtype=torch.long)
    systems=torch.eye(7)[[SYSTEMS.index(r["system"]) for r in rows]]
    keep=torch.arange(width)[None,:]<length[:,None]
    return full[:,:-1],full[:,1:].contiguous(),systems,keep,length


def state_digest(model):
    value=hashlib.sha256()
    for name,data in model.state_dict().items():
        value.update(name.encode())
        value.update(data.detach().contiguous().numpy().tobytes())
    return value.hexdigest()
