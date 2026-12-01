"""C2-constrained grouped beam search. Masks and sampling support remain frozen."""
from collections import Counter
from copy import copy
import time
import torch
from torch.nn import functional as F
from event43 import G,EOS,WINDOW
from mask30 import Masks, Prefix
from kv import KVDecoder
import generate as p16


def branch(batch_scores,local_score,prior_words,strength):
    n,w,v=local_score.shape
    score=batch_scores[:,:,None]+local_score-strength*prior_words[:,None]
    best,idx=score.flatten(1).topk(w,dim=-1)
    valid=best.isfinite()
    assert valid[:,0].all(), 'No admissible expansion'
    idx=torch.where(valid,idx,idx[:,:1])
    return best,idx//v,idx%v


def independent_copy(s):
    d=copy(s)
    d.covered=s.covered.copy()
    d.keys=s.keys.copy()
    d.words=s.words.copy()
    return d


@torch.inference_mode()
def decode_beams(net,rows,temperature,groups=2,width=2,strength=.5):
    start=time.monotonic()
    seats=len(rows)
    beams=groups*width
    x,p,s=p16.p15.inputs(rows,G)
    x=x.repeat_interleave(beams,0)
    p=p.repeat_interleave(beams,0)
    s=s.repeat_interleave(beams,0)
    m=KVDecoder(net)
    mask=Masks(G)
    states=[Prefix(G) for _ in range(len(x))]
    scores=torch.full((seats,groups,width),float('-inf'),device=x.device)
    scores[:,:,0]=0.
    ell=torch.zeros(seats,beams,device=x.device)
    tokens=torch.zeros_like(ell)
    dead=[None]*len(x)
    masks=[]
    warnings=Counter()
    for step in range(WINDOW):
        raw=m(x,prop=p,sym=s)[0][:,-1]
        rlog=F.log_softmax(raw,dim=-1).reshape(seats,beams,-1)
        legal=[]
        bit=[]
        for j,q in enumerate(states):
            a=mask.allowed_ids(q,WINDOW-step)
            if a==():
                dead[j]=step if dead[j] is None else dead[j]
                a=(EOS,); warnings['empty_mask']+=1
            legal.append(a)
            bm=0
            for t in (G.itos if a is None else a):bm|=1<<t
            bit.append(hex(bm))
        masks.append(bit)
        denied=torch.ones_like(raw,dtype=torch.bool,device='cpu')
        for j,a in enumerate(legal):
            if a is None:denied[j,:]=False
            else:denied[j,list(a)]=False
        logits=p16.p15.filtered((raw/temperature).masked_fill(denied.to(raw.device),float('-inf')),50,.9)
        ls=F.log_softmax(logits,dim=-1).reshape(seats,groups,width,-1)
        hamming=torch.zeros((seats,ls.shape[-1]),device=x.device)
        newparents=[]; newwords=[]; collect=[]
        for g in range(groups):
            best,orig,tok=branch(scores[:,g],ls[:,g],hamming,strength)
            newparents.append(orig+g*width)
            newwords.append(tok)
            collect.append(best)
            hamming.scatter_add_(1,tok,torch.isfinite(best).float())
        parents=torch.cat(newparents,dim=1)
        words=torch.cat(newwords,dim=1)
        selected=(parents+torch.arange(seats,device=x.device)[:,None]*beams).flatten()
        par,tok=selected.tolist(),words.flatten().tolist()
        old=states
        live=torch.tensor([old[i].phase!='ended' for i in par],device=x.device).reshape(seats,beams)
        pending=[independent_copy(old[i]) for i in par]
        dead=[dead[i] for i in par]
        for i,(state,t) in enumerate(zip(pending,tok,strict=True)):
            a=legal[par[i]]
            assert a is None or t in a
            state.append(G.itos[t])
        states=pending
        scores=torch.stack(collect,dim=1)
        q=F.one_hot(words,num_classes=rlog.shape[2]).bool()
        dl=rlog.gather(1,parents[:,:,None].expand(-1,-1,rlog.shape[-1])).masked_select(q).reshape(seats,beams)
        ell=ell.gather(1,parents)+dl*live
        tokens=tokens.gather(1,parents)+live
        x=torch.cat((x[selected],words.reshape(-1,1)),dim=1)
        for k,v in m.storage.values():
            # Both streams read only their populated past. Future slots remain uninitialized.
            k[:,:,:m.index+1].copy_(k[selected,:,:m.index+1])
            v[:,:,:m.index+1].copy_(v[selected,:,:m.index+1])
    tapes=x[:,1:].reshape(seats,beams,WINDOW).tolist()
    quality=(ell/tokens.clamp_min(1)).tolist()
    totals=tokens.tolist()
    joint=ell.tolist()
    active=scores.reshape(seats,beams).isfinite().tolist()
    alive=[dead[i:i+beams] for i in range(0,len(dead),beams)]
    out=[]
    for i,r in enumerate(rows):
        g=r['slot']%groups
        ix=range(g*width,(g+1)*width)
        j=max(ix,key=lambda j:(active[i][j], alive[i][j] is None, EOS in tapes[i][j],quality[i][j],-j))
        out.append(dict(chosen=j,all_beam_tokens=tapes[i],all_beam_quality=quality[i],
                        raw_nll=joint[i][j],length=int(totals[i][j]),seq=tapes[i][j],dead_step=alive[i][j],
                        active_beams=active[i],group=g))
    return out,dict(physical_steps=WINDOW,calculated_row_tokens=WINDOW*len(x),wall_s=time.monotonic()-start,
                    beams=beams,groups=groups,penalty=strength,anomalies=warnings,requests=seats)
