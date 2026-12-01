"""Grouped fixed-seed inference and prespecified confounder controls."""
from collections import defaultdict
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student_t, spearmanr

from common55 import DATA,ROLES,PHASES,RULES,dump,iterrows,load,write_rows
from io27 import SYSTEMS,VOCAB,EOS
from masks55 import SCHEMA

IDX={a:i for i,a in enumerate(SCHEMA)}
SEED0=550042

def mean(x):
    x=np.asarray(x)
    good=np.isfinite(x)
    return float(x[good].mean()) if good.any() else None

def read_unit(seed,scope):
    name=f"rollout_{seed}" if scope=="rollout" else scope
    manifest=list(iterrows(DATA/f"{name}_manifest.jsonl.gz"))
    with np.load(DATA/f"{name}_masks.npz",allow_pickle=False) as f:
        off, pos, chem, check=(f[x] for x in ("offsets","positions","composition","keys"))
    assert check.tolist()==[x["key"] for x in manifest]
    with np.load(DATA/f"metrics_{seed}_{scope}.npz",allow_pickle=False) as a:
        d={k:a[k] for k in a.files}
    if pos.shape[0]!=len(d["M1_nll"]): raise ValueError(scope)
    role,phase,n,edges,cov,_,budget,_,legal_n,*_=pos.T
    counts=np.diff(off)
    label=np.repeat(np.arange(len(manifest)),counts)
    crystal=np.repeat([q["group"] for q in manifest],counts)
    system=np.repeat([SYSTEMS.index(q["system"]) for q in manifest],counts)
    index=415-budget
    span=np.repeat(counts,counts)
    return dict(manifest=manifest,off=off,pos=pos,composition=chem,metrics=d,label=label,group=crystal,
                system=system,index=index,span=span,role=role,phase=phase,n=n,edges=edges,cov=cov,legal_n=legal_n,
                delta=d["M1_nll"]-d["M3_nll"])

def compare(y,high,low,group,seed,draws=False):
    use=np.isfinite(y)
    high=high&use;low=low&use
    assert not (high&low).any()
    if not high.any() or not low.any():
        return dict(n_high=int(high.sum()),n_low=int(low.sum()),delta=None,ci=None,p=None),None
    unique,inv=np.unique(group,return_inverse=True)
    m=len(unique)
    y=np.where(use,y,0.)
    tally=lambda w:np.bincount(inv,weights=w,minlength=m)
    ah,bh=tally(y*high),tally(high)
    al,bl=tally(y*low),tally(low)
    a=ah.sum()/bh.sum();b=al.sum()/bl.sum()
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,m,size=(5000,m))
    xh, xl=bh[idx].sum(1),bl[idx].sum(1)
    take=(xh>0)&(xl>0)
    boot=ah[idx[take]].sum(1)/xh[take]-al[idx[take]].sum(1)/xl[take]
    contribution=(ah-a*bh)/bh.sum()-(al-b*bl)/bl.sum()
    null=rng.choice((-1,1),size=(5000,m))@contribution
    result=dict(delta=float(a-b),high=float(a),low=float(b),
        n_high=int(high.sum()),n_low=int(low.sum()),high_groups=int((bh>0).sum()),low_groups=int((bl>0).sum()),
        groups=m,ci=np.quantile(boot,[.025,.975]).tolist() if boot.size else None,
        p=float((1+(abs(null)>=abs(a-b)).sum())/(len(null)+1)),
        draws=len(boot))
    return result,dict(bootstrap=boot,signflip=null,group=unique,ah=ah,al=al,bh=bh,bl=bl) if draws else None

def holm(rows):
    values={}; floor=0
    valid={a:v for a,v in rows.items() if v is not None}
    for i,k in enumerate(sorted(valid,key=valid.get)):
        floor=max(floor,min(1,(len(valid)-i)*valid[k]))
        values[k]=floor
    return values

def lookup(train,val,y):
    """Empirical expected difficulty from training only, with predefined coarse backoff."""
    def codes(d):
        a=d["phase"];b=np.minimum(d["index"]//48,8);c=np.minimum(d["n"]//4,5)
        return np.column_stack((a*54+b*6+c,a*9+b,a))
    keys=codes(train);new=codes(val)
    valid=np.isfinite(y)
    overall=y[valid].mean()
    answer=np.full(len(val["role"]),overall)
    for j in (2,1,0):
        n=np.bincount(keys[valid,j])
        mass=np.bincount(keys[valid,j],weights=y[valid])
        low=(new[:,j]<len(n))
        take=np.flatnonzero(low)
        take=take[n[new[take,j]]>=30]
        answer[take]=mass[new[take,j]]/n[new[take,j]]
    return answer

def onehot(values):
    _,inverse=np.unique(values,return_inverse=True)
    out=np.eye(int(max(inverse))+1)[inverse]
    return out[:,1:]

def block(*pieces):
    return np.column_stack(pieces)

def ridge_free_cluster(y,x,groups):
    finite=np.isfinite(y)&np.isfinite(x).all(1)
    y=y[finite];x=x[finite];groups=groups[finite]
    g,idx=np.unique(groups,return_inverse=True)
    if len(g)<3 or len(y)==0: return None
    x=np.c_[np.ones(x.shape[0]),x]
    # Moore-Penrose due to overlapping factors. Retain the tested effect only
    # if its coordinate is estimable under the actual common support.
    xtx=x.T@x
    bread=np.linalg.pinv(xtx,rcond=1.e-9,hermitian=True)
    rank=np.linalg.matrix_rank(xtx,tol=np.linalg.svd(xtx,compute_uv=False).max()*1e-9,hermitian=True)
    if abs((bread@xtx)[1,1]-1)>1e-4: return None
    b=bread@(x.T@y);res=y-x@b
    score=np.zeros((len(g),x.shape[1]))
    np.add.at(score,idx,x*res[:,None])
    adjust=len(g)/(len(g)-1)*(len(y)-1)/max(1,len(y)-rank)
    beta=b[1];stderr=np.sqrt(adjust*np.square(score@bread[:,1]).sum())
    c=student_t.ppf(.975,len(g)-1)
    denom=((y-y.mean())**2).sum()
    return dict(beta=float(beta),se=float(stderr),ci=[float(beta-c*stderr),float(beta+c*stderr)],
          p=float(2*student_t.sf(abs(beta/stderr),len(g)-1)) if stderr else None,
          positions=len(y),groups=len(g),rank=int(rank),r2=float(1-(res**2).sum()/denom) if denom else None)

def normalize(x):
    x=np.asarray(x,dtype=float)
    return (x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-8)

def model_bundle(train,val,pressure,flag):
    d=val["metrics"]
    type_context=block(onehot(val["role"]),onehot(val["phase"]))
    length=block(val["index"]/415,val["span"]/415,val["index"]/(np.maximum(val["span"],1)))
    chemical=np.unpackbits(val["composition"],axis=1,bitorder="little")
    keep=(chemical.sum(0)>=24)&(chemical.sum(0)<len(chemical))
    difficulty1=lookup(train,val,train["metrics"]["M1_nll"])
    difficulty2=lookup(train,val,train["metrics"]["M3_H2_nll"])
    support=block(val["n"],val["edges"],val["pos"][:,IDX["unique_elements"]],val["legal_n"],val["cov"],
                  onehot(val["system"]),chemical[:,keep],d["M0_entropy"],difficulty1,difficulty2)
    xx=normalize(block(type_context,length,support))
    def run(z,*x):
        return ridge_free_cluster(val["delta"],block(z,*x),val["group"])
    # Descriptive, because realized loss terms and labels are observed outcomes.
    results=dict(continuous_raw=run(pressure),continuous_type=run(pressure,normalize(type_context)),
       continuous_length=run(pressure,normalize(length)),continuous_type_length=run(pressure,normalize(block(type_context,length))),
       continuous_full=run(pressure,xx),active_full=run(flag,xx),
       continuous_no_final_length=run(pressure,normalize(block(type_context,length[:,0],support))),
       continuous_prefix_only=run(pressure,normalize(block(onehot(val["phase"]),length[:,0],support))),
       continuous_mle_realized_sensitivity=run(pressure,xx,normalize(d["M1_nll"])),
       continuous_mtp_realized_sensitivity=run(pressure,xx,normalize(d["M3_nll"])),
       continuous_quadratic_linear=run(pressure,pressure**2,xx),
       continuous_quadratic_second=run(pressure**2,pressure,xx))
    caps=[np.quantile(train["metrics"]["M1_r"],q) for q in (1/3,2/3,.95)]
    results["extreme_full"]=run(pressure>caps[2],xx)
    results["m0_pressure_full"]=run(d["M0_r"],xx)
    h2=d["M3_H2_nll"]
    ok=np.isfinite(h2)
    robust_h2=ridge_free_cluster(val["delta"][ok],block(-h2[ok],pressure[ok],xx[ok]),val["group"][ok])
    high_h2=ridge_free_cluster(h2,block(flag,xx),val["group"])
    results["h2_lower_NLL_to_H1_delta"]=robust_h2
    results["h2_transfer_active_interaction"]=ridge_free_cluster(val["delta"][ok],
        block(-h2[ok]*flag[ok],-h2[ok],flag[ok],pressure[ok],xx[ok]),val["group"][ok])
    results["h2_NLL_high_adjusted"]=high_h2
    for name,flag_a in (("top1",d["M1_top1_blocked"]),("top_p_changed",d["M1_candidate_xor"]>0)):
        results[name+"_additional_given_r"]=run(flag_a,pressure,xx)
    for j,category in enumerate(RULES):
        p_mass=d["M1_by_rule_mass"][:,j]
        results["rule_"+category]=run(p_mass,xx)
    for i,name in enumerate(ROLES[:-1]):
        use=val["role"]==i
        results["role_"+name]=ridge_free_cluster(val["delta"][use],block(pressure,xx)[use],val["group"][use])
    return results

def match(val,high,low,seed):
    d=val["metrics"]; params=(val["span"]/24,val["n"]/2,d["M1_nll"]/.35)
    pts=block(*params)
    key=val["system"]*100+val["role"]*10+val["phase"]
    valid=np.isfinite(pts).all(axis=1)
    results=[];candidates=0
    for cell in np.unique(key[high]):
        a=np.flatnonzero((key==cell)&high&valid)
        b=np.flatnonzero((key==cell)&low&valid)
        if not len(a) or not len(b): continue
        t=cKDTree(pts[b]); matched=t.query_ball_point(pts[a],1+1e-12,p=np.inf,return_sorted=True)
        candidates+=sum(bool(x) for x in matched)
        available=set(b)
        # Scarcer positions first, then ascending row ID. Nearest available fixed metric.
        for j in sorted(range(len(a)),key=lambda q:(len(matched[q]),int(a[q]))):
            x=a[j]
            possible=[b[h] for h in matched[j] if b[h] in available]
            if not possible: continue
            z=min(possible,key=lambda v:(float(np.square(pts[x]-pts[v]).sum()),int(v)))
            available.remove(z)
            results.append((x,z))
    if not results: return dict(n=0,n_high=int(high.sum()),possible=candidates),[]
    a,b=np.array(results).T
    diff=val["delta"][a]-val["delta"][b]
    g=np.unique(np.concatenate([val["group"][a],val["group"][b]]))
    ix={g:i for i,g in enumerate(g)}
    h1=np.array([ix[x] for x in val["group"][a]])
    h2=np.array([ix[x] for x in val["group"][b]])
    rng=np.random.default_rng(seed)
    sec=[]
    for _ in range(10):
        weights=rng.poisson(1,size=(500,len(g)))
        w1,w2=weights[:,h1],weights[:,h2]
        w=np.where(h1==h2,w1,w1*w2)
        yes=w.sum(1)>0
        sec.append((w[yes]@diff)/w[yes].sum(1))
    out=[dict(high_row=int(i),low_row=int(j),high_group=val["group"][i],low_group=val["group"][j],
              high_index=int(val["index"][i]),low_index=int(val["index"][j]),delta=float(E))
              for i,j,E in zip(a,b,diff,strict=True)]
    return dict(n=len(diff),n_high=int(high.sum()),possible=candidates,unmatched=int(high.sum())-len(diff),groups=len(g),
          same_group_pairs=int((h1==h2).sum()),delta=float(diff.mean()),ci=np.quantile(np.concatenate(sec),[.025,.975]).tolist(),
          max_length_distance=int(max(abs(val["span"][a]-val["span"][b]))),max_node_distance=int(max(abs(val["n"][a]-val["n"][b]))),
          max_mle_realized_nll_distance=float(max(abs(d["M1_nll"][a]-d["M1_nll"][b])))),out

def describe(v,take):
    d=v["metrics"]
    return dict(positions=int(take.sum()),crystals=len(set(v["group"][take])),H1_MLE=mean(d["M1_nll"][take]),
        H1_K2=mean(d["M3_nll"][take]),delta=mean(v["delta"][take]),H2_K2=mean(d["M3_H2_nll"][take]),
        H2_positions=int(np.isfinite(d["M3_H2_nll"][take]).sum()),MLE_TF2=mean(d["M1_TF_next2"][take]),
        pressure_MLE=mean(d["M1_r"][take]),pressure_K2=mean(d["M3_r"][take]),
        top1_blocked_MLE=mean(d["M1_top1_blocked"][take]),top1_blocked_K2=mean(d["M3_top1_blocked"][take]),
        topk_removed_MLE=mean(d["M1_k_blocked"][take]),topk_removed_K2=mean(d["M3_k_blocked"][take]),
        topp_removed_MLE=mean(d["M1_p_blocked"][take]),topp_removed_K2=mean(d["M3_p_blocked"][take]),
        topp_changed_MLE=mean((d["M1_candidate_xor"]>0)[take]),topp_changed_K2=mean((d["M3_candidate_xor"]>0)[take]),
        TV_MLE=mean(d["M1_sample_tv"][take]),TV_K2=mean(d["M3_sample_tv"][take]))

def teacher(seed):
    train=read_unit(seed,"A_train")
    val=read_unit(seed,"A_val")
    d=val["metrics"]; tr=train["metrics"]; y=val["delta"]
    q=np.quantile(tr["M1_r"],[1/3,2/3,.95])
    q_m0=np.quantile(tr["M0_r"],2/3)
    q_m3=np.quantile(tr["M3_r"],[1/3,2/3,.95])
    active=d["M1_r"]>q[1];low=d["M1_r"]<=q[0]
    rng=SEED0+seed
    primary,tape=compare(y,active,~active,val["group"],rng,draws=True)
    np.savez_compressed(DATA/f"crystal_bootstrap_seed_{seed}.npz",**tape)
    rules=d["M1_by_rule_applies"]
    activation={"rule":val["legal_n"]<len(VOCAB),"top1":d["M1_top1_blocked"],"topk":d["M1_k_blocked"]>0,
                "topp_removed":d["M1_p_blocked"]>0,"topp_changed":d["M1_candidate_xor"]>0,
                "shared_start_high":d["M0_r"]>q_m0,"k2_high":d["M3_r"]>q_m3[1]}
    effects={key:compare(y,b,~b,val["group"],rng)[0] for key,b in activation.items()}
    secp=holm({k:x["p"] for k,x in effects.items()})
    for k,v in secp.items(): effects[k]["holm"]=v
    roles={name:describe(val,val["role"]==i) for i,name in enumerate(ROLES) if (val["role"]==i).any()}
    strata={"all":np.ones(len(y),bool),"low":low,"middle":(~low)&(~active),"high":active,"not_high":~active,
            "eos_ready":val["pos"][:,IDX["complete_before"]]==1,
            "eos_forbidden":(rules[:,RULES.index("eos")]),
            "within_two_tokens_of_eos":val["span"]-val["index"]<=2,**activation}
    for i,r in enumerate(RULES): strata["rule_"+r]=rules[:,i]
    cells={}
    for j in range(len(SYSTEMS)):
        take=val["system"]==j
        if take.any():
            cells[SYSTEMS[j]]=compare(y,take&active,take&~active,val["group"],rng)[0]
    composition={}
    for j,name in ((1,"single"),(2,"binary"),(3,"ternary"),(4,"four_plus")):
        el=val["pos"][:,IDX["unique_elements"]]
        take=el==j if j<4 else el>=4
        composition[name]=compare(y,take&active,take&~active,val["group"],rng)[0]
    models=model_bundle(train,val,d["M1_r"],active)
    for keys in (["rule_"+r for r in RULES],["role_"+r for r in ROLES[:-1]]):
        adjusted=holm({k:models[k]["p"] if models[k] else None for k in keys})
        for k,v in adjusted.items(): models[k]["holm"]=v
    mtch,manifest=match(val,active,low,rng)
    write_rows(DATA/f"matches_{seed}.jsonl.gz",manifest)
    by_rule={}
    for i,r in enumerate(RULES):
        take=rules[:,i]
        by_rule[r]=dict(positions=int(take.sum()),single=int((take&(rules.sum(1)==1)).sum()),
              overlapping=int((take&(rules.sum(1)>1)).sum()),mean_removed_MLE=mean(d["M1_by_rule_mass"][:,i]),
              mean_exclusive_MLE=mean(d["M1_exclusive_by_rule_mass"][:,i]),
              mean_removed_K2=mean(d["M3_by_rule_mass"][:,i]),mean_exclusive_K2=mean(d["M3_exclusive_by_rule_mass"][:,i]))
    combinations=defaultdict(int)
    for bits in rules:
        combinations["+".join(r for r,b in zip(RULES,bits) if b)]+=1
    ok=np.isfinite(d["M3_H2_nll"])
    h2_corr=float(spearmanr(-d["M3_H2_nll"][ok],y[ok]).statistic)
    frozen={}
    from common55 import cell
    for a in ("M1","M3"):
        q_hist=load(cell(seed,a)/"step_2000/validation.json")
        frozen[a]={"archived_BF16":q_hist["nll"],"new_FP32":mean(d[a+"_nll"]),
                   "difference":mean(d[a+"_nll"])-q_hist["nll"]}
    result=dict(seed=seed,thresholds=q.tolist(),threshold_m0=float(q_m0),threshold_m3=q_m3.tolist(),primary=primary,
        strata={k:describe(val,x) for k,x in strata.items()},role=roles,effects=effects,models=models,match=mtch,
        crystal_systems=cells,composition=composition,by_rule=by_rule,rule_combinations=dict(combinations),
        h2_raw_spearman=h2_corr,frozen_nll_reproduction=frozen)
    dump(DATA/f"teacher_{seed}.json",result)
    print(seed,primary,mtch,models["active_full"],models["h2_lower_NLL_to_H1_delta"],flush=True)

if __name__=="__main__":
    teacher(int(sys.argv[1]))
