"""Small CPU algebra reference for a causal recurrent adapter with an addressed node bank."""
import json
from pathlib import Path
import sys
import gzip

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parents[1]

class ReferenceMixer(nn.Module):
    def __init__(self,width=24,heads=4,state_dim=8,slots=20):
        super().__init__()
        assert width%heads==0
        self.h,self.p,self.n,self.slots=heads,width//heads,state_dim,slots
        self.x=nn.Linear(width,width);self.b=nn.Linear(width,heads*state_dim)
        self.c=nn.Linear(width,heads*state_dim);self.dt=nn.Linear(width,heads)
        self.log_decay=nn.Parameter(torch.zeros(heads))
        self.read=nn.Linear(width,width,bias=False)
        self.out=nn.Linear(width*2,width,bias=False)
        self.base=nn.Linear(width,31)
        self.gate=nn.Parameter(torch.zeros(()))

    def reset(self,x):
        b,d=x.shape
        return (x.new_zeros(b,self.h,self.p,self.n),x.new_zeros(b,self.slots,d),
                torch.zeros(b,self.slots,dtype=torch.bool,device=x.device))

    def step(self,z,write,read,state):
        state0,bank,valid=state
        batch,width=z.shape
        dt=nn.functional.softplus(self.dt(z)).reshape(batch,self.h,1,1)
        alpha=torch.exp(-dt*self.log_decay.exp().view(1,self.h,1,1))
        x=self.x(z).reshape(batch,self.h,self.p,1)
        b=self.b(z).reshape(batch,self.h,1,self.n)
        c=self.c(z).reshape(batch,self.h,1,self.n)
        state1=alpha*state0+dt*x*b
        y=(state1*c).sum(-1).reshape(batch,width)
        i=torch.arange(batch)
        valid_query=(read>=0)&(read<self.slots)
        j=read.clamp(0,self.slots-1)
        got=self.read(bank[i,j])*((valid[i,j]&valid_query)[:,None])
        residual=self.out(torch.cat((y,got),-1))
        mask=(write>=0)&(write<self.slots)
        q=write[mask]
        bank1=bank.clone();valid1=valid.clone()
        bank1[i[mask],q]=z[mask]
        valid1[i[mask],q]=True
        return self.base(z+self.gate*residual),(state1,bank1,valid1)

    def forward(self,x,write,read,state=None):
        state=self.reset(x[:,0]) if state is None else state
        ys=[]
        for z,w,r in zip(x.unbind(1),write.unbind(1),read.unbind(1),strict=True):
            y,state=self.step(z,w,r,state)
            ys.append(y)
        return torch.stack(ys,1),state

def algebra():
    torch.set_num_threads(1)
    torch.manual_seed(560042)
    m=ReferenceMixer().eval()
    x=torch.randn(2,96,24)
    w=torch.full((2,96),-1,dtype=torch.long)
    r=w.clone()
    w[:,3:13]=torch.arange(10)
    r[:,2]=0;r[:,6]=9;r[:,50]=0;r[:,76]=5
    old,_=m(x,w,r)
    err0=float((old-m.base(x)).abs().max())
    assert err0<=1e-7
    m.gate.fill_(1.)
    plan,state1=m(x,w,r)
    q,s=m(x[:,:32],w[:,:32],r[:,:32])
    for cut in (32,63,96):
        if cut==32:continue
        start=q.shape[1]
        tail,s=m(x[:,start:cut],w[:,start:cut],r[:,start:cut],s)
        q=torch.cat((q,tail),1)
    assert torch.equal(q,plan) and all(torch.equal(a,b) for a,b in zip(s,state1))
    corrupt=x.clone();corrupt[:,51:]=2*x[:,51:]+0.3
    ww=w.clone();ww[:,56]=8
    rr=r.clone();rr[:,75]=12
    y,_=m(corrupt,ww,rr)
    assert torch.equal(y[:,:51],plan[:,:51])
    no_node=r.clone();no_node[:,2]=-1;no_node[:,6]=-1
    empty,_=m(x,w,no_node)
    assert torch.equal(empty[:,:13],plan[:,:13])
    h0=r.clone();h0[:,50]=-1
    no_far,_=m(x,w,h0)
    read_effect=float((no_far[:,50]-plan[:,50]).abs().max())
    assert read_effect>1e-5
    # Slot relabelling transports writes and reads together, preserving residual.
    perm=torch.randperm(20)
    flip=lambda z:torch.where(z>=0,perm[z.clamp_min(0)],z)
    yp,_=m(x,flip(w),flip(r))
    assert torch.equal(yp,plan)
    return dict(reference_parameters=sum(p.numel() for p in m.parameters()),gate_off_max_abs=err0,
                cached_max_abs=float((q-plan).abs().max()),suffix_max_abs=float((y[:,:51]-plan[:,:51]).abs().max()),
                missing_address_zero=True,slot_permutation_max_abs=float((yp-plan).abs().max()),long_range_read_effect=read_effect)

def lengths():
    p=HERE.parent/"P55_constraint_triggered_mtp/data"
    result={}
    for f in ("A_train","A_val"):
        lens=[];ages=[];ns=[]
        with gzip.open(p/f"{f}_manifest.jsonl.gz","rt") as z:
            for line in z:
                row=json.loads(line)
                roles=row["roles"];ids=row["ids"][1:]
                refs={}; node=0
                lens.append(len(roles))
                for t,(role,idx) in enumerate(zip(roles,ids,strict=True)):
                    if role==1:
                        refs[node]=t;node+=1
                    if role in (2,3):
                        # Verified historical vocabulary contiguous endpoint words, not merely token IDs.
                        token=VOCAB[idx]
                        assert token.isdecimal() and int(token) in refs
                        ages.append(t-refs[int(token)])
                ns.append(node)
        result[f]=dict(groups=len(lens),length_quantiles=np.quantile(lens,[0,.25,.5,.75,.95,1]).tolist(),
            endpoint_positions=len(ages),reference_lag_quantiles=np.quantile(ages,[.5,.75,.95,1]).tolist(),
            beyond64=float(np.mean(np.array(ages)>64)),beyond128=float(np.mean(np.array(ages)>128)),
            beyond256=float(np.mean(np.array(ages)>256)),node_count_percentiles=np.quantile(ns,[.5,.95,1]).tolist())
    return result

def costs():
    d=512;inner=1024;n=64;heads=16;g=1;conv=4
    dda=2*inner+2*n*g+heads
    m=(d*dda)+(inner+2*g*n)*(conv+1)+3*heads+inner+inner*d
    d0=12*d*d;attn_cache=lambda t:16*2*d*t*2
    recurrent_cache=(inner*n+(inner+2*g*n)*conv)*2
    out={}
    for t in (32,64,128,145,256,415):
        full=16*(2*d0*t+2*d*t*(t+1))
        sm=2*(d*dda+inner*d)*t+5*inner*n*t
        light=2*(512*128+128*(2*256+128+4)+256*128+128*512)*t+5*256*64*t
        out[t]=dict(transformer_core_FLOP=full,transformer_attention_interaction_fraction=16*2*d*t*(t+1)/full,
                    KV_bytes_BF16=attn_cache(t),SSM2x_cache_bytes_BF16=2*recurrent_cache,
                    two_full_ssm_adapter_forward_FLOP=2*sm,two_low_rank_adapter_forward_FLOP=2*light)
    return dict(Mamba2_512_mixer_params=m,SSM_cache_per_layer_bytes=recurrent_cache,
                SSM_FP32_cache_multiplier=2,case=out,formula_limit="Analytic causal core FLOPs, kernel/layout omitted")

if __name__=="__main__":
    root=HERE.parents[1]
    VOCAB=json.loads((root/"data/splits/split_manifest_v2.json").read_text())["vocab"]
    with torch.inference_mode():
        results=dict(causal=algebra(),cohort=lengths(),compute=costs(),official_kernel_executed=False)
    (HERE/"hybrid_architecture/cpu.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))
