"""Falsify future dependence across prefixes, graph rows and CPU attention."""
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import load,vocab,dump
from constraints import Grammar
from graph_bias import RelationTape,PrefixBias,relation_codes,attention


def tape(g,words):
    t=RelationTape(g)
    for x in words:
        t.feed(x)
    return t


def hand_check(g):
    root=(">","Na","Cl","0")
    t=tape(g,root)
    assert t.prefix.partial==(0,) and not t.prefix.edges and not t.prefix.current_cov
    assert t.prefix.components==2 and list(t.prefix.axis_counts)==[0,0,0]
    assert not t.prefix.eos() and t.row()[-1,1]==0
    t.feed("1")
    before=t.row().copy()
    assert t.prefix.partial==(0,1) and not t.prefix.edges
    assert t.prefix.components==2 and list(t.prefix.axis_counts)==[0,0,0]
    assert t.row()[-2,0]==5 and not before[:,1].any()
    t.feed("+oo")
    assert t.prefix.edges==[(0,1,"+oo")] and t.prefix.current_cov=={0,1}
    assert t.prefix.components==1 and list(t.prefix.axis_counts)==[1,0,0]
    assert t.row()[-2,1]==3 and t.prefix.eos() is False
    first=(">","Na")
    a=relation_codes(g,first+("Cl","0","1","+oo"))
    b=relation_codes(g,first+("0","0","+oo"))
    assert np.array_equal(a[:2,:2],b[:2,:2])
    x=root+("1","ooo")
    y=root+("1","+oo")
    a=relation_codes(g,x)
    b=relation_codes(g,y)
    assert np.array_equal(a[:-1,:-1],b[:-1,:-1])
    assert not np.array_equal(a[-1],b[-1])
    poisoned=tape(g,(">","Na","0","9","+oo","0","0","+oo"))
    assert poisoned.prefix.phase=="unknown" and not poisoned.row().any()
    ready=tape(g,(">","Na","0","0","+oo","0","0","o+o","0","0","oo+"))
    assert ready.prefix.eos()
    assert ready.feed("<").role=="EOS" and ready.feed("<").role=="PAD"
    assert not ready.row().any() and not ready.prefix.eos()


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    g=Grammar(vocab())
    hand_check(g)
    torch.manual_seed(181842)
    torch.set_num_threads(1)
    rng=np.random.default_rng(181842)
    rows=load()
    ids=rng.choice(len(rows),size=160,replace=False)
    b=PrefixBias(4)
    with torch.no_grad():
        b.distance.normal_(std=.06)
        b.edge.normal_(std=.06)
    token=nn.Embedding(183,32)
    token.weight.data.mul_(.2)
    kvm=nn.Linear(32,96)
    cases=[]
    max_error=0.
    max_off=0.
    max_zero=0.
    with torch.inference_mode():
        for j in ids:
            e=rows[j]
            base=(">",*e.words)
            cut=int(rng.integers(2,len(base)-1))
            shorter=base[:cut+1]
            suffix=tuple(g.itos[int(x)] for x in rng.integers(0,183,size=len(base)-cut))
            replaced=base[:cut]+suffix
            baseline=relation_codes(g,base)
            previous=tape(g,base[:cut]).prefix.snapshot()
            for variant in (shorter,replaced):
                adjusted=relation_codes(g,variant)
                assert np.array_equal(baseline[:cut,:cut],adjusted[:cut,:cut])
                assert previous==tape(g,variant[:cut]).prefix.snapshot()
            # Architecture check on observed prefix chunks uses nonzero tables.
            n=min(len(base),128)
            c=min(max(2,cut),n-1)
            a=base[:n]
            candidate=(a[:c]+tuple(g.itos[int(i)] for i in rng.integers(0,183,size=n-c)))
            def process(words,enabled,layer):
                c_np=relation_codes(g,words)
                x=token(torch.tensor([[g.stoi[k] for k in words]]))
                q,k,v=(u.reshape(1,len(words),4,8).transpose(1,2) for u in kvm(x).chunk(3,dim=-1))
                code=torch.from_numpy(c_np)[None]
                out=attention(q,k,v,layer,code,enabled=enabled)
                native=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
                return out,native
            active,native=process(a,True,b)
            changed,_=process(candidate,True,b)
            truncated,_=process(a[:c],True,b)
            err=max((active[:,:,:c]-changed[:,:,:c]).abs().max().item(),
                    (active[:,:,:c]-truncated).abs().max().item())
            assert err<=1e-6
            off,_=process(a,False,b)
            inactive,_=process(a,True,PrefixBias(4))
            err_off=(off-native).abs().max().item()
            err_zero=(inactive-native).abs().max().item()
            assert err_off==0 and err_zero<=1e-6
            max_error=max(max_error,err)
            max_off=max(max_off,err_off)
            max_zero=max(max_zero,err_zero)
            cases.append(dict(group=e.group,cut=cut,words=len(base),checked_prefix=c,fp32_max_error=err))
    assert not torch.cuda.is_initialized()
    dump("data/causality_audit.json",dict(groups=len(cases),same_prefix_relation_mismatches=0,
        same_prefix_state_mismatches=0,hand_cases_pass=True,max_attention_delta=max_error,
        close_native_exact=max_off,zero_bias_delta=max_zero,receipts=cases))
    print("PASS: 160 structure prefixes and paired suffixes, typed edge witnesses, zero/off and nonzero CPU Attention",flush=True)


if __name__=="__main__":
    main()
