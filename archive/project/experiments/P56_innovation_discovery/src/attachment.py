"""CPU-only H5 hook proof on the original MatterGPT checkpoint and fixed, observed prefixes."""
import gzip
import hashlib
import json
from pathlib import Path
import socket

import torch
from torch import nn

from hybrid import ReferenceMixer
from constraints import Grammar, State
from data45 import START, START_SHA
from io27 import STOI,VOCAB,SYSTEMS
from model27 import model,read_weight

HERE=Path(__file__).resolve().parents[1]

def addresses(x):
    gram=Grammar(STOI)
    W=[];R=[]
    for tokens in x.tolist():
        s=State(gram)
        writes=[];reads=[]
        for t,z in enumerate(tokens):
            w=r=-1
            if t:
                word=VOCAB[z]
                old=s.phase
                n=s.n
                s.append(word)
                if s.phase=="atoms" and s.n==n+1:w=n
                if old in ("atoms","edge") and s.phase=="second":r=s.u
            writes.append(w);reads.append(r)
        W.append(writes);R.append(reads)
    return tuple(torch.tensor(a) for a in (W,R))

class Attached(nn.Module):
    def __init__(self):
        super().__init__()
        self.dn=nn.Linear(512,128,bias=False)
        self.core=ReferenceMixer(width=128,heads=4,state_dim=16)
        self.up=nn.Linear(31,512,bias=False)
        self.alpha=nn.Parameter(torch.zeros(()))
        self.core.gate.fill_(1.)
    def run(self,m,x,p,s):
        w,r=addresses(x)
        def modify(unused,args,output):
            z,_=self.core(self.dn(output[:,1:]),w,r)
            return torch.cat((output[:,:1],output[:,1:]+self.alpha*self.up(z)),1)
        handle=m.linear.register_forward_hook(modify)
        try:
            return m(x,prop=p,sym=s)[0]
        finally:
            handle.remove()

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def main():
    assert socket.gethostname()=="compute-2"
    assert digest(START)==START_SHA
    torch.set_num_threads(3);torch.manual_seed(560042)
    val=HERE.parent/"P55_constraint_triggered_mtp/data/A_val_manifest.jsonl.gz"
    with gzip.open(val,"rt") as f: rows=[json.loads(z) for z in f if len(json.loads(z)["ids"])>80][:3]
    x=torch.tensor([z["ids"][:70] for z in rows])
    p=torch.tensor([[z["energy"]] for z in rows],dtype=torch.float32)
    s=torch.eye(7)[[SYSTEMS.index(z["system"]) for z in rows]]
    frozen=model().eval()
    frozen.load_state_dict(read_weight(START),strict=True)
    a=Attached().eval()
    plain=frozen(x,prop=p,sym=s)[0]
    off=a.run(frozen,x,p,s)
    assert torch.equal(plain,off)
    a.alpha.fill_(1.)
    on=a.run(frozen,x,p,s)
    alternate=x.clone();alternate[:,41:]=(alternate[:,41:]+31)%183
    masked=a.run(frozen,alternate,p,s)
    error=float((on[:,:41]-masked[:,:41]).abs().max())
    assert error<1.e-5
    got=a.run(frozen,x,p+1.,s)
    cond=float((on-got).abs().max())
    assert cond>1.e-4 and float((on-off).abs().max())>0
    assert digest(START)==START_SHA
    out=dict(scope="one frozen CPU architecture hook on archived prefixes and reference recurrence, no official CUDA kernel",
             n_examples=len(rows),sequence_length=x.shape[1],base_parameter_count=sum(w.numel() for w in frozen.parameters()),
             adapter_reference_params=sum(w.numel() for w in a.parameters()),off_equivalence="bitwise",causality_max_abs=error,
             changed_condition_logits_max_abs=cond,raw_checkpoint_sha=START_SHA)
    (HERE/"hybrid_architecture/mattergpt_hook.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)

if __name__=="__main__":
    with torch.inference_mode(): main()
