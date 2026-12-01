"""Descriptive playback context. This script has no effect on the preregistered decision."""
from collections import Counter,defaultdict
import csv
import numpy as np
from scipy.special import logsumexp
from p109io import *

def main():
    vocab=read((P108/read(P108/"inference/scheduler_config.json")["files"]["vocabulary"]).resolve())
    eos=vocab["<"]
    archive=defaultdict(dict)
    for r in rows(P108/"manifests/P108_prefix_group_manifest.csv"):
        if r["type"]=="same_structure_equivalent":archive[r["group_id"]][r["view"]]=r
    derived=[]
    for scope in ("pilot","test"):
        plan=read(M/f"{scope}_pairs.json")
        with np.load(D/f"{scope}_logits.npz",allow_pickle=False) as f:
            z=f["logits"].astype(float)
        tab=rows(D/f"{scope}_per_pair.csv")
        assert len(plan)==len(z)==len(tab)
        for x,r,v in zip(plan,tab,z,strict=True):
            assert r["group_id"]==x["group_id"]
            evidence=archive[r["group_id"]]
            gold=[int(evidence[x[f"{arm}_view_sha256"]]["next_token"]) for arm in ("A","B")]
            support=x["legal"]
            scores=v[[0,2]][:,support]
            chosen=[support[j] for j in np.argmax(scores,axis=-1)]
            prob=np.exp(scores-logsumexp(scores,axis=1)[:,None])
            p=prob[:,support.index(eos)] if eos in support else (0.,0.)
            derived.append(dict(panel=scope,group_id=r["group_id"],position=x["position"],phase=x["phase"],
               gold_a=gold[0],gold_b=gold[1],teacher_eos_both=gold==[eos,eos],
               eos_permitted=eos in support,raw_c2_AB_js=float(r["legal_AB_JS"]),eos_mass_a=float(p[0]),
               eos_mass_b=float(p[1]),top1_a=chosen[0],top1_b=chosen[1],top1_eos_flip=(chosen[0]==eos)!=(chosen[1]==eos),
               teacher_label_flip=gold[0]!=gold[1]))
    emit(D/"descriptive_eos_context.csv",derived)
    summary=[]
    for scope in ("pilot","test"):
        z=[r for r in derived if r["panel"]==scope]
        assert z
        for k in ("all","teacher_EOS_both","other"):
            rs=[r for r in z if k=="all" or (r["teacher_eos_both"]==(k=="teacher_EOS_both"))]
            summary.append(dict(panel=scope,subset=k,n=len(rs),mean_JS=float(np.mean([r["raw_c2_AB_js"] for r in rs])) if rs else None,
                eos_top1_flips=sum(r["top1_eos_flip"] for r in rs),teacher_next_token_diff=sum(r["teacher_label_flip"] for r in rs)))
    emit(D/"descriptive_eos_summary.csv",summary)
    r=next(r for r in rows(P104/"reports/P104_generation_by_seed.csv") if r["seed"]=="10401" and r["arm"]=="MLE")
    n=int(r["requests"])
    data=dict(requests=n,decode="C2",seed=10401,reasonable_cif=round(float(r["cif_success_pct"])*n/100),
         reasonable_unique=round(float(r["reasonable_unique_pct"])*n/100),alignn_joint=round(float(r["ALIGNN_joint_pct"])*n/100),
         p0_joint=round(float(r["P0_joint_pct"])*n/100),
         sample_relation="historical unrestricted generation from same model; unrelated to same-state A/B logits")
    save(D/"historical_endpoint_context.json",data)

if __name__=="__main__":main()
