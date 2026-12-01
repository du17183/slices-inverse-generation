"""Descriptive statistics and trained readout-off interventions."""
import torch
from torch.nn import functional as F


def summarize(is_new, method, model, x,y,p,s,valid,refs,far,tags,z,mechanism,extra):
    if not is_new:
        return
    from models92 import full_state
    net=model.base
    meta=full_state(x,net.roles,net.endpoint,net.periods)
    if method=="PRA":
        pos=(meta["first"][:,None]+torch.arange(20)[None,:]).clamp_max(x.shape[1]-1)
        keys=tags["key"]
        query=tags["query"]
        selector=torch.arange(20)[None,None,:]<meta["n"].unsqueeze(-1)
        scores=(query @ keys.transpose(1,2))/96**.5
        ld=scores[refs].masked_fill(~selector[refs],-torch.inf).log_softmax(-1)
        ep=net.endpoint[y[refs]]
        assert (ep>=0).all()
        order=ld.argsort(-1,descending=True)
        far_rows=far[refs]
        exact=order[:,0].eq(ep)
        top3=order[:,:3].eq(ep[:,None]).any(-1)
        ent=-(ld.masked_fill(~ld.isfinite(),0.)*ld.exp()).sum(-1)
        mechanism["pointer"].append(dict(n=len(ep),top1=int(exact.sum()),top3=int(top3.sum()),
            far=int(far_rows.sum()),far_top1=int((exact&far_rows).sum()),entropy_sum=float(ent.sum()),
            mixture_gate_sum=float(tags["gate"].sigmoid().squeeze(-1)[refs].sum())))
    elif method=="HET":
        cells=meta["event"]&valid
        count=meta["event"].cumsum(1)
        previous=count.clamp_min(1)-1
        q,k,v=tags["qkv"].chunk(3,dim=-1)
        q,k=(a.unflatten(-1,(4,24)).transpose(1,2) for a in (q,k))
        score=(EMAIL_REDACTED(-1,-2))/24**.5
        n=score.shape[-1]
        allow=torch.ones(n,n,dtype=torch.bool).tril()
        prob=score.masked_fill(~allow,-torch.inf).softmax(-1)
        attended=prob.diagonal(dim1=2,dim2=3).mean(1)
        diag=attended.gather(1,previous)
        event_vector=tags["up"]
        reads=event_vector[valid].norm(dim=-1)
        mechanism["event_delta"].append(dict(n=int(valid.sum()),commits=int(cells.sum()),mean_readout_norm=float(reads.mean()),
            mean_committed_event_self_attention=float(diag[cells].mean()),committed_one_token_nodes=int((cells&~meta["edge"]).sum()),
            committed_three_token_edges=int((cells&meta["edge"]).sum())))
        if not extra["event_examples"]:
            extra["event_examples"].append(dict(vectors=event_vector[0,:min(12,event_vector.shape[1]),:12].tolist(),
                                                 phase=meta["phase"][0,:12].tolist(), count=count[0,:12].tolist(),
                                                 head0_attention_to_first_8_events=prob[0,0,:8,:8].tolist()))
    elif method=="FEPT":
        logp=z.log_softmax(-1)
        ids=net.roles[y.clamp_min(0)]
        mass=torch.stack([logp[...,ids2].logsumexp(-1) for ids2 in net.structure.groups],dim=-1)
        corr=mass.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
        gold=logp.gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        mechanism["role_delta"].append(dict(n=int(valid.sum()),role_top1=int((mass.argmax(-1).eq(ids)&valid).sum()),
             sum_role_nll=float(-corr[valid].sum()),sum_value_nll=float((corr-gold)[valid].sum()),
             mean_role_delta_norm=float(tags["role_gate"][valid].norm(dim=-1).mean())))
    elif method=="PSCT":
        mechanism["state_delta"].append(dict(n=int(valid.sum()), mean_affine_norm=float(tags["affine"][valid].norm(dim=-1).mean())))
    off_buf={key:value for key,value in tags.items()}
    net.enabled=False
    off=net(x,prop=p,sym=s)[0]
    net.enabled=True
    def loss(v):
        return float(F.cross_entropy(v.float().transpose(1,2),y,ignore_index=-100,reduction="sum"))
    mechanism["disabled_nll"].append(dict(n=int(valid.sum()),nll_on_sum=loss(z),nll_off_sum=loss(off)))
    tags.clear()
    tags.update(off_buf)
