"""Reweight immutable teacher-forced P63 logits on their exact original prefixes."""
from collections import defaultdict
import numpy as np
import torch
from p65 import *
from event43 import G,BOS,EOS
from mask30 import Prefix,Masks
from infer import filtered

def summarize(s,p,mid):
    return dict(entropy=-torch.special.xlogy(p,p).sum(1).mean().item(),
       top1=p.max(1).values.mean().item(),EOS=p[:,EOS].mean().item(),
       endpoint=p[:,[G.stoi[w] for w in G.indices]].sum(1).mean().item(),
       periodic_label=p[:,[G.stoi[w] for w in G.labels]].sum(1).mean().item(),
       support=p.gt(0).sum(1).float().mean().item(),
       JS_from_T09=(.5*torch.special.xlogy(s,s/mid).nan_to_num().sum(1)+
           .5*torch.special.xlogy(p,p/mid).nan_to_num().sum(1)).mean().item())

def probs(z,t,apply_filter):
    z=z/t
    if apply_filter: z=filtered(z,50,.9)
    return z.softmax(-1)

def main():
    cpu();torch.set_num_threads(1)
    lock=read(P63/'manifests/input_lock.json')
    data=read(lock['views']['val']['path'])[:24]
    phase=defaultdict(list)
    masks=Masks(G)
    labels=[]; allow=[]
    for r in data:
        for _ in range(2):
            seq=r['A0']
            assert seq[0]==BOS and seq[-1]==EOS
            state=Prefix(G)
            for step,token in enumerate(seq[1:]):
                phase[state.phase].append(len(labels))
                if token==EOS: phase['target_EOS'].append(len(labels))
                labels.append(token)
                mask=masks.allowed_ids(state,415-step)
                assert token in mask,(r['group'],step)
                allow.append(mask)
                state.append(G.itos[token])
    phase['all']=list(range(len(labels)))
    m=torch.zeros((len(labels),len(G.stoi)),dtype=torch.bool)
    for i,a in enumerate(allow):m[i,list(a)]=True
    stats=[]; files={}
    for name,path in [('Frozen',P63/'runs/diagnostic_0000/diagnostic_logits/A0.pt'),
        ('K2 Step2000',P63/'runs/diagnostic_2000/diagnostic_logits/A6.pt')]:
        files[str(path)]=sha(path)
        tape=torch.load(path,weights_only=True,map_location='cpu')
        z=tape['logits']
        assert (tape['labels']==torch.tensor(labels)).all() and torch.isfinite(z).all()
        assert z.shape==m.shape
        for mode,zz,fl in [('raw',z,False),('C0',z,True),('C2',z.masked_fill(~m,-torch.inf),True)]:
            a=probs(zz,.9,fl); b=probs(zz,1.08,fl)
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            mid=(a+b)*.5
            # Define 0 log(0/0) as exactly zero before accumulation.
            for p,ids in phase.items():
                aa=a[ids]; bb=b[ids]; mm=mid[ids].clamp_min(torch.finfo(torch.float32).tiny)
                for t,v in [(.9,aa),(1.08,bb)]:
                    k=summarize(aa,v,mm)
                    if t==.9:k['JS_from_T09']=0.
                    stats.append(dict(model=name,prefix_phase=p,mode=mode,T=t,n=len(ids),**k,
                         support_turnover=float((aa.gt(0)!=bb.gt(0)).sum(1).float().mean())))
    table('temperature_analysis/prefix_temperature_reweighting.csv',stats)
    write('temperature_analysis/logit_sources.json',dict(tapes=files,original_view_sha=lock['views']['val']['sha'],
        original_context_groups=len(data),replayed_prefixes=len(labels),physical_forwards=0))
    assert not torch.cuda.is_initialized()
    print('Label-aligned archived logit readouts',len(labels),flush=True)

if __name__=='__main__':main()
