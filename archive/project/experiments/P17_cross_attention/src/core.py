"""Extend MatterGPT using independently normalized condition tokens."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
SOURCE = ROOT / "repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
sys.path.append(str(SOURCE))
from model import MatterGPT, MatterGPTConfig
from utils import set_seed

PLAN = json.loads((HERE/"configs/design.json").read_text())
DEVELOP = json.loads((ROOT/"configs/development.json").read_text())
SPLIT = json.loads((ROOT/"data/splits/split_manifest_v2.json").read_text())
TASKS = tuple(DEVELOP["objectives"])
SYSTEMS = ("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".partial")
    with temp.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    temp.rename(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def path_base(task, seed):
    return ROOT/f"experiments/baseline_{task}_seed{seed}"


def source_rows(split):
    with (ROOT/f"data/splits/{split}.csv").open() as f:
        return list(csv.DictReader(f))


def train_statistics():
    rows=source_rows("train")
    out={}
    for name in ("formation_energy_per_atom","band_gap"):
        x=torch.tensor([float(r[name]) for r in rows],dtype=torch.float64)
        assert torch.isfinite(x).all()
        s=x.std(unbiased=False).item()
        assert s>0
        out[name]={"mean":x.mean().item(),"sd":s,"count":len(x)}
    return out


class PropertyMemory(nn.Module):
    def __init__(self,width,means,sds):
        super().__init__()
        p=len(means)
        self.values=nn.Parameter(torch.empty(p,width))
        self.type_vector=nn.Parameter(torch.empty(p,width))
        self.null=nn.Parameter(torch.empty(1,width))
        for weight in (self.values,self.type_vector,self.null):
            nn.init.normal_(weight,std=.02)
        self.register_buffer("mean",torch.tensor(means,dtype=torch.float32))
        self.register_buffer("sd",torch.tensor(sds,dtype=torch.float32))

    def forward(self, prop, missing):
        if prop.ndim!=2 or prop.shape[-1]!=len(self.mean):
            raise ValueError("Property vector schema mismatch")
        if missing is None:
            missing=torch.zeros_like(prop,dtype=torch.bool)
        if missing.shape!=prop.shape or missing.dtype!=torch.bool:
            raise ValueError("Expected boolean property padding mask")
        clean=torch.where(missing,self.mean,prop)
        normalized=(clean-self.mean)/self.sd
        x=normalized[:,:,None]*self.values[None]+self.type_vector[None]
        valid=(~missing).any(dim=1,keepdim=True)
        memory=torch.cat((x,self.null[None].expand(len(prop),-1,-1)),dim=1)
        return clean,memory,torch.cat((missing,valid),dim=1)


class ConditionalResidual(nn.Module):
    def __init__(self,width,heads,arm):
        super().__init__()
        self.arm=arm
        self.heads=heads
        self.norm=nn.LayerNorm(width)
        if arm=="M4":
            self.condition_norm=nn.LayerNorm(width)
            self.hidden=nn.Linear(2*width,2*width)
            self.output=nn.Linear(2*width,width)
        else:
            self.query=nn.Linear(width,width)
            self.key=nn.Linear(width,width)
            self.value=nn.Linear(width,width)
            self.output=nn.Linear(width,width)
        if arm=="M3":
            self.gate=nn.Linear(2*width,width)
            nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def split(self,x):
        return x.reshape(*x.shape[:-1],self.heads,x.shape[-1]//self.heads).transpose(1,2)

    def forward(self,h,memory,mask,inspect=False):
        normalized=self.norm(h)
        probabilities=None
        gate=None
        if self.arm=="M4":
            weights=(~mask).to(memory.dtype).unsqueeze(-1)
            pooled=self.condition_norm((memory*weights).sum(1)/weights.sum(1))
            inp=torch.cat((normalized,pooled[:,None].expand(-1,h.shape[1],-1)),-1)
            residual=self.output(F.gelu(self.hidden(inp)))
        else:
            q=self.split(self.query(normalized))
            k=self.split(self.key(memory))
            v=self.split(self.value(memory))
            raw=(q @ k.transpose(-2,-1))*(q.shape[-1]**-.5)
            probabilities=raw.masked_fill(mask[:,None,None,:],float("-inf")).softmax(-1)
            a=(probabilities @ v).transpose(1,2).reshape_as(h)
            residual=self.output(a)
            if self.arm=="M3":
                gate=self.gate(torch.cat((normalized,a),-1)).sigmoid()
                residual=residual*gate
        out=h+residual
        return (out,probabilities,gate) if inspect else out


class ExtendedMatterGPT(nn.Module):
    def __init__(self,base,means,sds,arm,sites=None):
        super().__init__()
        self.base=base
        self.arm=arm
        self.sites=tuple(sites or PLAN["sites"])
        if min(self.sites)<1 or max(self.sites)>len(base.blocks_1):
            raise ValueError("Insertion index is outside the property stream")
        d=base.config.n_embd
        self.memory=PropertyMemory(d,means,sds)
        self.modules_by_site=nn.ModuleDict({
            str(i):ConditionalResidual(d,base.config.n_head,arm) for i in self.sites})

    def get_block_size(self):
        return self.base.get_block_size()

    def forward(self,tokens,targets=None,prop=None,sym=None,*,enabled=True,missing=None,inspect=False):
        if not enabled:
            return self.base(tokens,targets=targets,prop=prop,sym=sym)
        b,t=tokens.shape
        if t>self.get_block_size():
            raise ValueError("Native context limit exceeded")
        net=self.base
        raw,memory,mask=self.memory(prop,missing)
        indices=torch.ones_like(tokens)
        type_indices=tokens.new_zeros((b,1))
        embed=net.drop(net.tok_emb(tokens)+net.pos_emb[:,:t]+net.type_emb(indices))
        x=torch.cat((net.prop_nn(raw.unsqueeze(1))+net.type_emb(type_indices),embed),dim=1)
        s=torch.cat((net.sym_nn(sym).unsqueeze(1)+net.type_emb(type_indices+2),embed),dim=1)
        diagnostics={}
        trace=[]
        for i,layer in enumerate(net.blocks_1,start=1):
            x,trace_self=layer(x)
            trace.append(trace_self)
            if str(i) in self.modules_by_site:
                result=self.modules_by_site[str(i)](x,memory,mask,inspect)
                if inspect:
                    x,attn,gate=result
                    diagnostics[str(i)]={"attention":attn,"gate":gate}
                else:
                    x=result
        for layer in net.blocks_2:
            s,trace_self=layer(s)
            trace.append(trace_self)
        fused=net.ln_f(net.linear(torch.cat((x,s),-1)))
        logits=net.head(fused)[:,1:]
        loss=None if targets is None else F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))
        return logits,loss,diagnostics if inspect else trace,fused[:,1:] if inspect else embed


def build(task,seed,arm,statistics):
    folder=path_base(task,seed)
    config=read(folder/"config.yaml")
    provenance=read(folder/"provenance.json")
    assert config["params"]["n_layer"]==8 and config["params"]["block_size"]==415
    assert provenance["source_commit"]=="94ef8e079b69c37138159805e3c701b8df87a5d7"
    assert sha(folder/"baseline.pt")==provenance["weight_sha256"]
    set_seed(seed)
    base=MatterGPT(MatterGPTConfig(**config["params"]))
    base.load_state_dict(torch.load(folder/"baseline.pt",map_location="cpu",weights_only=True),strict=True)
    if arm in ("M0","M1"):
        return base,provenance
    fields=DEVELOP["objectives"][task]["labels"]
    return ExtendedMatterGPT(base,[statistics[k]["mean"] for k in fields],[statistics[k]["sd"] for k in fields],arm),provenance


def vocab_for(task,seed):
    vocab=read(path_base(task,seed)/"vocab.json")["stoi"]
    assert vocab=={x:i for i,x in enumerate(sorted(SPLIT["vocab"]))}
    return vocab


def tensors(split,task,seed):
    fields=DEVELOP["objectives"][task]["labels"]
    vocab=vocab_for(task,seed)
    rows=source_rows(split)
    work=[]
    for r in rows:
        tokens=[vocab[">"]]+[vocab[w] for w in r["SLICES"].strip().split(" ")]
        tokens+=[vocab["<"]]*(416-len(tokens))
        assert len(tokens)==416
        work.append(tokens)
    y=torch.tensor(work,dtype=torch.long)
    props=torch.tensor([[float(r[k]) for k in fields] for r in rows],dtype=torch.float32)
    assert torch.isfinite(props).all()
    systems=torch.eye(7)[[SYSTEMS.index(r["crystal_system"]) for r in rows]]
    return y[:,:-1].contiguous(), y[:,1:].contiguous(), props, systems
