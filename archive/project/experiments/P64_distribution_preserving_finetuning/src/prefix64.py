"""Fixed-prefix probability diagnostics on CPU, with the P30 exact C2 mask."""
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from event43 import G
from mask30 import Masks, Prefix
from io30 import WINDOW
from train62 import prepare,selected_rows
from p64 import H,P62,MILESTONES,SEEDS,read,write,seed
from plan64 import RESPONSE
from generate64 import spec
from weights64 import base,load_spec


def contexts():
    v=read(P62/'equivalent_views/val.json')
    r=sorted(v,key=lambda g:seed('KL prefix',g['group']))[:24]
    entries=selected_rows(r,'A0',recode=True)[::2]
    x,y,p,s=prepare(entries,'cpu')
    stages=[]
    full=torch.zeros((*y.shape,len(G.stoi)),dtype=torch.bool)
    for i,z in enumerate(entries):
        ids=z[0]
        state=Prefix(G)
        mask=Masks(G)
        for j,k in enumerate(ids[1:]):
            valid=mask.allowed_ids(state,WINDOW-j)
            assert k in valid,(r[i]['group'],j,k,valid)
            full[i,j,list(valid)]=True
            state.append(G.itos[k])
        stages.extend(z[3])
    keep=y.ne(-100)
    write('manifests/fixed_prefix_groups.json',dict(groups=[g['group'] for g in r],positions=int(keep.sum()),
         model_context='canonical SLICES teacher forcing; observed validation energy; native filter before top-k/top-p'))
    return x,p,s,keep,full[keep],torch.tensor(stages)


def means(start,current,gates,roles):
    def probability(z):
        return dict(raw=z.log_softmax(-1),masked=z.masked_fill(~gates,-torch.inf).log_softmax(-1))
    a=probability(start)
    b=probability(current)
    r={}
    for mode in a:
        p=a[mode].exp()
        q=b[mode].exp()
        both=p>0
        k=torch.where(both,p*(a[mode]-b[mode]),0.).sum(-1)
        entropy=-torch.special.xlogy(q,q).sum(-1)
        top=q.amax(-1)
        eos=q[:,G.stoi['<']]
        uv=q[:,[G.stoi[str(i)] for i in range(len(G.indices))]].sum(-1)
        image=q[:,[G.stoi[j] for j in G.labels]].sum(-1)
        labels=('header','atom','U','V','periodic','EOS')
        raw=torch.stack((k,entropy,top,eos,uv,image),dim=1)
        keys=('kl','entropy','top1','eos_probability','index_probability','image_probability')
        r[mode]={'all':dict(zip(keys,raw.mean(0).tolist()))}
        for i,label in enumerate(labels):
            if (roles==i).any():
                r[mode][label]=dict(zip(keys,raw[roles==i].mean(0).tolist()))
    return r


@torch.inference_mode()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(3)
    x,p,s,keep,gates,roles=contexts()
    src=base()
    m=load_spec(src,spec(101,'A0',0))
    def score(net,cc=p):
        return net(x,prop=cc,sym=s)[0][keep].float()
    start=score(m)
    def cgap(net):
        lo=score(net,torch.full_like(p,RESPONSE[0]))
        hi=score(net,torch.full_like(p,RESPONSE[-1]))
        y=means(lo,hi,gates,roles)
        return {mode:v['all']['kl'] for mode,v in y.items()}
    res={'start':dict(prob=means(start,start,gates,roles),condition_kl=cgap(m))}
    for sd in SEEDS:
        for arm in ('A1','A2','A3','A5','A6'):
            for step in MILESTONES[1:]:
                q=spec(sd,arm,step)
                net=load_spec(src,q)
                r=dict(prob=means(start,score(net),gates,roles))
                if step==2000:
                    r['condition_kl']=cgap(net)
                res[f'{sd}:{arm}:{step}']=r
        for label,ac,ab in [('restore_property',0.,1.),('restore_sequence',1.,0.)]:
            net=load_spec(src,spec(sd,'A6',2000,ac,ab))
            res[f'{sd}:{label}']=dict(prob=means(start,score(net),gates,roles),condition_kl=cgap(net))
        write('metrics/prefix_distribution.json',res)
        print(sd,'prefix probabilities complete',flush=True)


if __name__=='__main__':
    run()
