"""Separate REVA token-level robustness from fully evaluated C2 endpoints."""
from collections import defaultdict
import numpy as np
from scipy.special import softmax
from core112 import *
from stats111 import effect,holm
from analysis112 import cond,averages
from select111 import measure,QUALITY
from equivalent_view_validator import TOKENS,GRAMMAR,C2
from mask30 import Prefix

SEEDS_REVA=(11201,11202,11203)
ARMS_REVA=("A0","A1","A2","A3")

def legal(seq):
    st=Prefix(GRAMMAR)
    reverse={i:w for w,i in TOKENS.items()}
    for t in seq[1:-1]:st.append(reverse[t])
    return sorted(C2.allowed_ids(st,416-len(seq)+1))

def read_logits(path,choices):
    filed=[]
    with np.load(path,allow_pickle=False) as f:
        raw=f["logits"]
        assert np.isfinite(raw).all()
        for g,z in zip(f["group"],raw.swapaxes(0,1),strict=True):
            r=choices[g]
            a,b=[legal(r[tag]) for tag in ("A0","A1")]
            assert a==b and a
            p,q=softmax(z[:,a],axis=1)
            k=min(5,len(a))
            top0=set(np.argsort(-p)[:k]);top1=set(np.argsort(-q)[:k])
            filed.append(dict(group=str(g),agreement=len(top0&top1)/k,
                 variance=float(np.mean(np.square(p-q))/4.),
                 next_argmax_match=int(p.argmax()==q.argmax())))
    return filed

def main():
    tot=[]
    pred=[]
    for n in SEEDS_REVA:
        for arm in ARMS_REVA:
            root=D/"models"/str(n)/arm
            out=read(root/"done.json")
            tot.append(dict(seed=n,model=arm,steps=out["steps"],tokens=out["training"]["tokens"],
                  views=out["training"]["views"],train_event_s=out["training"]["event_s"],wall_s=out["wall_s"],
                  validation=out["validation"],best=out["best"]["step"],checkpoint_sha=out["checkpoint_sha"]))
            for panel,reference in (("heldout_structure","test"),("seen_unseen","seen_unseen")):
                rows_=read(root/(panel+".json"))
                targets={r["group"]:r for r in read(D/f"reva_{reference}.json")}
                pairs=read_logits(root/(panel+".npz"),targets)
                lookup={r["group"]:r for r in pairs}
                for q in rows_:
                    pred.append(dict(target=q["group"],seed=n,model=arm,method=panel,view=q["tag"],nll=q["nll"],tokens=q["tokens"],
                                     **{k:lookup[q["group"]][k] for k in ("agreement","variance","next_argmax_match")}))
    emit(D/"reva_training_summary.csv",tot)
    emit(D/"reva_prediction_groups.csv",pred)
    contrasts=[]
    for arm in ("A1","A2","A3"):
        for panel in ("heldout_structure","seen_unseen"):
            for base in ("A0","A1") if arm!="A1" else ("A0",):
                for view in ("A0","A1"):
                    p=[r for r in pred if r["view"]==view]
                    for metric in ("nll","agreement","variance","next_argmax_match"):
                        z=cond(p,[(base,panel,-1),(arm,panel,1)],metric)
                        contrasts.append(dict(arm=arm,baseline=base,panel=panel,view=view,metric=metric,**z))
    main_rows=[r for r in contrasts if r["arm"] in ("A2","A3") and r["baseline"]=="A0" and r["view"]=="A1" and r["metric"]=="nll"]
    holm(main_rows)
    emit(D/"reva_prediction_contrasts.csv",contrasts)
    root=D/"reva"
    gs=[dict(target=p["target_id"],seed=p["seed"],model=p["policy"],method="free",**measure(p,[0,1,2],3))
                for p in read(root/"pools.json")]
    for r in gs:assert len(r["selected_ids"])==3
    assert len(gs)==1248
    out=[]
    for arm in ARMS_REVA:
        for n in SEEDS_REVA:
            u=[p for p in gs if p["model"]==arm and p["seed"]==n]
            assert len(u)==104
            out.append(dict(arm=arm,seed=n,n=312,**{q:averages([v[q] for v in u]) for q in
               (*QUALITY,"unique_ratio","geometry","cluster_coverage","native","parsed","relax","eform_mae","gap_mae")}))
    emit(root/"free_generation_by_seed.csv",out)
    emit(root/"free_generation_by_target.csv",gs)
    gs_effect=[]
    for a in ("A1","A2","A3"):
        for base in ("A0","A1") if a!="A1" else ("A0",):
            for f in (*QUALITY,"unique_ratio","geometry","cluster_coverage","native","parsed","relax","eform_mae","gap_mae"):
                z=cond(gs,[(base,"free",-1),(a,"free",1)],f)
                gs_effect.append(dict(arm=a,baseline=base,metric=f,**z))
    emit(root/"free_generation_effects.csv",gs_effect)
    decision={}
    for a in ("A2","A3"):
        rr=[r for r in main_rows if r["arm"]==a]
        robust=len(rr)==2 and all(r["delta"]<=-.2 and r["ci95"][1]<0 and r["holm"]<.05 and r["seed_ci95"][1]<0 for r in rr)
        qual=[r for r in gs_effect if r["arm"]==a and r["baseline"]=="A0" and r["metric"] in ("valid","unique_ratio","eform_hit","joint")]
        ni=all(r["noninferiority_lcb"]>=-.02 and r["seed_ci95"][0]>=-.02 for r in qual)
        degraded=any(r["ci95"][1]<-.02 for r in qual)
        décision="GO" if robust and ni else "CONDITIONAL GO" if robust and not degraded else "STOP"
        decision[a]=dict(verdict=décision,robust=robust,ni=ni,quality=qual,nll=rr)
    save(root/"REVA_decision.json",decision)
    print({a:x["verdict"] for a,x in decision.items()},flush=True)
if __name__=="__main__":main()
