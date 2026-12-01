"""Slot conditioning of the frozen MDLM clean product, and local repair."""
from dataclasses import dataclass
import time

import torch

from audit61 import verdict
from data60 import G, BOS, EOS, PAD, MASK
from edit60 import BANNED, replay
from mdlm60 import inpaint, reverse_prob

END_IDS=tuple(G.stoi[str(i)] for i in range(len(G.indices)))
LABEL_IDS=tuple(sorted(G.stoi[v] for v in G.labels))


@dataclass
class Layout:
    roles: tuple
    edges: tuple
    n: int


def layout(ids):
    # Uses P43 parser only to determine public role/slot boundaries; discards
    # edge payloads. No original hidden endpoint is carried by this object.
    events=replay(ids)
    roles=[0]*len(ids)
    edges=[]
    for e in events:
        if e[1]=="EDGE":
            slots=tuple(range(e[2],e[3]))
            if len(slots)!=3:
                raise ValueError("Unsupported periodic label span in frozen P43 codec")
            u,v,l=slots
            roles[u]=roles[v]=1
            roles[l]=2
            edges.append(slots)
    return Layout(tuple(roles),tuple(edges),sum(e[1]=="NODE" for e in events))


def inv_cdf(prob,u):
    c=prob.cumsum(-1).clamp(max=1)
    # Make the last supported category close the interval. Include trailing
    # zero-mass categories in the closed tail to avoid selecting a banned ID.
    ix=torch.arange(prob.shape[-1],device=prob.device)
    last=torch.where(prob>0,ix,-1).amax(-1)
    c=torch.where(ix>=last.unsqueeze(-1),1.,c)
    return torch.searchsorted(c.contiguous(),u.unsqueeze(-1).contiguous(),right=True).squeeze(-1)


def two_role(logits_u,logits_v,support,update,u_draw,v_draw,known_u,known_v):
    """Exact two-role product conditional, marginalized for one-role reveal."""
    log_u=torch.where(known_u>=0,torch.where(torch.arange(logits_u.shape[-1],device=logits_u.device)==known_u,0.,-torch.inf),logits_u)
    log_v=torch.where(known_v>=0,torch.where(torch.arange(logits_v.shape[-1],device=logits_v.device)==known_v,0.,-torch.inf),logits_v)
    log_p=(log_u[:,None]+log_v[None,:]).masked_fill(~support,-torch.inf)
    log_z=torch.logsumexp(log_p.flatten(),0)
    if not bool(torch.isfinite(log_z)):
        return None,None
    p=(log_p-log_z).exp()
    a=known_u
    b=known_v
    if update[0]:
        a=inv_cdf(p.sum(1),u_draw)
    if update[1]:
        v=p[a] if update[0] else p.sum(0)
        b=inv_cdf(v/v.sum(),v_draw)
    return (a,b),(log_p,log_z)


def static_support(roles,n,device,dynamic):
    v=torch.arange(PAD+1,device=device)
    ep=torch.tensor(END_IDS,device=device)
    lab=torch.tensor(LABEL_IDS,device=device)
    address=(v==ep[:,None])
    legal_index=address.any(0)
    addr=(address[None,:,:] & (torch.arange(len(ep),device=device)[None,:,None]<n[:,None,None])).any(1)
    result=(v!=PAD)&(v!=BOS)&(v!=EOS)
    typed=torch.where((roles==1).unsqueeze(-1),(addr if dynamic else legal_index).unsqueeze(-2),
                        torch.where((roles==2).unsqueeze(-1),(v==lab[:,None]).any(0),result))
    return typed,ep


def exact_batch(seq,role_logits,draw,reveal,unk,edges,n,ep,mapping,t,trace,rejected):
    """Condition each affected edge on its projected fixed-slot coverage factor."""
    values=mapping[seq.gather(1,edges.flatten(1)).reshape_as(edges)[:,:,:2]]
    active=edges[:,:,0]>0
    is_unknown=unk.gather(1,edges[:,:,:2].flatten(1)).reshape_as(values)&active[:,:,None]
    declared=torch.arange(len(ep),device=seq.device)[None,:]<n[:,None]
    counts=torch.zeros_like(declared,dtype=torch.long)
    vals=values.clamp(min=0).flatten(1)
    counts.scatter_add_(1,vals,((values>=0)&active[:,:,None]).flatten(1).long())
    missing=declared & (counts==0)
    nm=missing.sum(-1)
    slots=is_unknown.sum((1,2))
    local=is_unknown.sum(-1)
    need=nm[:,None]-slots[:,None]+local
    r=reveal.gather(1,edges[:,:,:2].flatten(1)).reshape_as(values)&active[:,:,None]
    # All support factors equal the typed/dynamic product if need<=0.
    todo=((need>0) & r.any(-1)).nonzero().tolist()
    correction=[]
    for b,j in todo:
        u,v=(int(x) for x in edges[b,j,:2])
        unknown=values[b,j]
        miss=missing[b]
        m1=(miss & (unknown[0]<0)).long()
        m2=(miss & (unknown[1]<0)).long()
        gain=m1[:,None]+m2[None,:]-torch.diag(m1*m2)
        support=gain>=need[b,j]
        # Normalize only over dynamic-domain clean probabilities and observed value.
        lu=torch.log_softmax(role_logits[b,u,ep],0)
        lv=torch.log_softmax(role_logits[b,v,ep],0)
        flags=r[b,j].tolist()
        ans,d=two_role(lu,lv,support,flags,draw[b,u],draw[b,v],unknown[0],unknown[1])
        if ans is None:
            rejected[b]="NO_LOCAL_JOINT_SUPPORT"
            correction.append((b,u,seq[b,u]))
            correction.append((b,v,seq[b,v]))
            continue
        lp,z=d
        sel=[int(a) for a in ans]
        for k,slot in enumerate((u,v)):
            if flags[k]:
                correction.append((b,slot,ep[ans[k]]))
        # This representation fixes the full finite support without truncation.
        nz=torch.isfinite(lp).nonzero()
        trace[b].append(dict(step=t,slots=[u,v],reveal=flags,required_new=int(need[b,j]),
             missing=miss.nonzero().flatten().tolist(),known=unknown.tolist(),chosen=sel,
             pairs=nz.tolist(),probabilities=(lp[torch.isfinite(lp)]-z).exp().tolist(),log_z=float(z)))
    return correction


def cached_local_repair(ids,scores,positions,lay,tape,limit=8):
    """Frontier repair with the reveal-time logits; immutable tokens never move."""
    result=ids[:]
    selectable=set(positions)
    actions=[]
    assignments={q:role for q,role in enumerate(lay.roles)}
    for _ in range(limit):
        d=verdict(result[1:])
        if d["cause"]=="C2_PASS":
            break
        ix=d["at"]
        if ix in selectable:
            allowed=sorted(set(d["legal_ids"]) & set(END_IDS if assignments[ix]==1 else LABEL_IDS))
        elif d["cause"]=="EOS_UNCOVERED":
            missing=d["missing"]
            refs=[result[p] for e in lay.edges for p in e[:2]]
            candidates=[p for p in sorted(selectable,reverse=True) if assignments[p]==1 and refs.count(result[p])>1]
            if not candidates:
                break
            ix=candidates[0]
            allowed=[END_IDS[j] for j in missing]
        else:
            break
        if not allowed:
            break
        w=torch.softmax(scores[ix,allowed].float(),0)
        k=int(inv_cdf(w,tape[ix]))
        value=allowed[k]
        if result[ix]==value:
            break
        actions.append((ix,result[ix],value,d["cause"],float(w[k])))
        result[ix]=value
    return result,actions


@torch.inference_mode()
def sample(model,ids,positions,layouts,arm,steps,condition,generator_seed):
    dev=ids.device
    g=torch.Generator(device=dev).manual_seed(generator_seed)
    if arm=="A1":
        result=inpaint(model,ids,positions,steps,g,BANNED,condition)
        return result,[[] for _ in layouts],[None for _ in layouts],0.
    if arm=="A4":
        saved=torch.zeros((*ids.shape,PAD+1),device=dev)
        def capture(x,c):
            logits=model(x,c)
            saved.copy_(torch.where(((x==MASK)&positions).unsqueeze(-1),logits.float(),saved))
            return logits
        proposed=inpaint(capture,ids,positions,steps,g,BANNED,condition)
        start=time.perf_counter()
        tape=torch.rand(ids.shape,device=dev,generator=g).cpu()
        traces=[];out=[]
        saved=saved.cpu()
        for i,lay in enumerate(layouts):
            row,tr=cached_local_repair(proposed[i].tolist(),saved[i],positions[i].nonzero().flatten().tolist(),lay,tape[i])
            traces.append(tr)
            out.append(row)
        return torch.tensor(out,device=dev),traces,[None for _ in layouts],time.perf_counter()-start

    n=torch.tensor([l.n for l in layouts],device=dev)
    length=ids.shape[1]
    roles=torch.tensor([l.roles+(0,)*(length-len(l.roles)) for l in layouts],device=dev)
    if torch.any(positions & (roles==0)):
        raise ValueError("Only edge payload slots are writable")
    edge_count=max(len(l.edges) for l in layouts)
    edges=torch.tensor([l.edges+((0,0,0),)*(edge_count-len(l.edges)) for l in layouts],device=dev)
    support,ep=static_support(roles,n,dev,arm!="A2")
    mapping=torch.full((MASK+1,),-1,device=dev)
    mapping[ep]=torch.arange(len(ep),device=dev)
    tr=[[] for _ in layouts]
    fail=[None for _ in layouts]
    x=ids.masked_fill(positions,MASK)
    constraint_host=0.
    for i in range(steps):
        unknown=x==MASK
        logits=model(x,condition).float()
        begin=time.perf_counter()
        logits=logits.masked_fill(~support,-torch.inf)
        gate=torch.rand(x.shape,device=dev,generator=g)<reverse_prob(1-i/steps,1-(i+1)/steps)
        drawn=torch.rand(x.shape,device=dev,generator=g)
        reveal=gate&unknown
        next_tokens=inv_cdf(logits.softmax(-1),drawn)
        if arm=="A5":
            updates=exact_batch(x,logits,drawn,reveal,unknown,edges,n,ep,mapping,i,tr,fail)
            for b,slot,v in updates:
                next_tokens[b,slot]=v
        x=torch.where(reveal,next_tokens,x)
        constraint_host+=time.perf_counter()-begin
    for k,why in enumerate(fail):
        if why:
            # Fail closed; original structure remains in the shared pool only.
            x[k]=ids[k].masked_fill(positions[k],MASK)
    return x,tr,fail,constraint_host
