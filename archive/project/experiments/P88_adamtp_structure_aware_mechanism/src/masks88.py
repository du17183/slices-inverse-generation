"""Assign explicit auxiliary label masks at matched offsets, role counts and event budget."""
from itertools import product

import numpy as np

from common88 import CFG, ROLES, SEED, uid
from events88 import ROLE

SPANS=(2,3)
STRUCT=tuple(ROLE[k] for k in CFG["balanced_priority"])
PATTERNS=tuple(product(range(2),repeat=3))
COMPONENTS=(ROLE["U"],ROLE["V"],ROLE["PERIOD"])

def shifted(values,span,width=None):
    width=values.shape[1] if width is None else width
    out=np.full((len(values),width),-1,dtype=values.dtype)
    out[:,:width-span+1]=values[:,span-1:width]
    return out

def candidates(roles,width=None):
    t=np.stack([shifted(roles,k,width) for k in SPANS])
    return t,t>=0

def role_counts(mask,target_roles):
    return np.array([np.bincount(t[m],minlength=len(ROLES)) for m,t in zip(mask,target_roles,strict=True)],dtype=np.int32)

def allocate(capacity,total):
    """Capped water fill in fixed priority order. Header is used only after the structural pool."""
    quota=np.zeros_like(capacity)
    remaining=int(total)
    capacity=capacity.copy()
    for order in (STRUCT,(ROLE["HEADER"],ROLE["UNKNOWN_ROLE"])):
        active=[i for i in order if capacity[i]]
        while remaining and active:
            quantum=max(1,remaining//len(active))
            for i in active:
                take=min(quantum,int(capacity[i]),remaining)
                remaining-=take
                capacity[i]-=take
                quota[i]+=take
            active=[i for i in active if capacity[i]]
    assert remaining==0
    return quota

def covered_events(mask,event_ids,roles):
    """Count edge events seeing 0/1/2/3 unique component targets under either head."""
    reached=np.zeros(roles.shape,bool)
    for span,sel in zip(SPANS,mask,strict=True):
        reached[:,span-1:] |= sel[:,:1-span]
    edge=np.where(roles==ROLE["U"])
    assert np.all(roles[edge[0],edge[1]+1]==ROLE["V"]) and np.all(roles[edge[0],edge[1]+2]==ROLE["PERIOD"])
    assert np.array_equal(event_ids[edge],event_ids[edge[0],edge[1]+2])
    depth=sum(reached[edge[0],edge[1]+i].astype(np.uint8) for i in range(3))
    return np.bincount(depth,minlength=4).tolist()

def group_labels(target_roles,eligible,event_ids,roles,scores,quota):
    mask=np.zeros_like(eligible)
    left=quota.copy()
    ri,ti=np.where(roles==ROLE["U"])
    if len(ri):
        anchors=ti[:,None,None]+np.arange(3)[None,:,None]-np.array([1,2])[None,None,:]
        valid=anchors>=0
        weights=np.where(valid,scores[ri[:,None,None],np.maximum(anchors,0)],-np.inf)
        priorities=weights.max(axis=(1,2))
        flat=mask.reshape(2,-1)
        width=roles.shape[1]
        n=0
        for j in np.lexsort((ti,ri,-priorities)):
            row=int(ri[j])
            triples=sorted(PATTERNS,key=lambda p:(-sum(float(weights[j,k,s]) for k,s in enumerate(p)),p))
            for pattern in triples:
                if not all(valid[j,k,s] and left[s,COMPONENTS[k]] for k,s in enumerate(pattern)):
                    continue
                for k,s in enumerate(pattern):
                    a=int(anchors[j,k,s])
                    assert not flat[s,row*width+a]
                    assert target_roles[s,row,a]==COMPONENTS[k] and eligible[s,row,a]
                    flat[s,row*width+a]=True
                    left[s,COMPONENTS[k]]-=1
                n+=1
                break
            if not np.any(left[:,COMPONENTS],axis=0).all():
                break
    else:
        n=0
    for q in range(2):
        for role,take in enumerate(left[q]):
            if take:
                ids=np.flatnonzero((eligible[q]&~mask[q]&(target_roles[q]==role)).ravel())
                a=scores.ravel()[ids]
                assert np.isfinite(a).all() and len(ids)>=take
                take_ids=ids[np.lexsort((ids,-a))[:take]]
                mask[q].ravel()[take_ids]=True
    return mask,n

def matched(arm,reference,roles,event_ids,scores,step,stage):
    targets,eligible=candidates(roles)
    assert reference.shape==eligible.shape and np.all(~reference|eligible)
    target_budget=reference.sum(axis=(1,2))
    old_quota=role_counts(reference,targets)
    cap=role_counts(eligible,targets)
    quota=np.stack([allocate(c,total) for c,total in zip(cap,target_budget,strict=True)])
    chosen=np.zeros_like(eligible)
    n=0
    if stage=="warm":
        return reference.copy(),0,old_quota
    if arm=="StructureAware":
        chosen,n=group_labels(targets,eligible,event_ids,roles,scores,quota)
    else:
        for j,k in enumerate(SPANS):
            rng=np.random.default_rng(uid(SEED,stage,step,arm,k))
            if arm=="RandomMatched":
                pools=[(np.flatnonzero(eligible[j].ravel()),target_budget[j])]
            else:
                limits=old_quota if arm=="TypeMatchedRandom" else quota
                pools=[(np.flatnonzero((targets[j]==i).ravel()),t) for i,t in enumerate(limits[j])]
            for ids,t in pools:
                if t:
                    chosen[j].ravel()[rng.choice(ids,t,replace=False)]=True
    assert np.all(~chosen|eligible) and np.array_equal(chosen.sum(axis=(1,2)),target_budget)
    if arm!="RandomMatched":
        assert np.array_equal(role_counts(chosen,targets),old_quota if arm=="TypeMatchedRandom" else quota)
    return chosen,n,role_counts(chosen,targets)
