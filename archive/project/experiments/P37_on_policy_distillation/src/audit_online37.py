"""Replay saved trace identities and recompute both distributions and gradients' input."""
from collections import Counter
import csv

import numpy as np
import torch

from common37 import HERE,RUN,DATA,PLAN,EOS,TC,STOI,VOCAB,teacher_logp,gkd,read,dump,digest
from constraints import Grammar
from infer import filtered
from rollout37 import Scan


def main():
    torch.set_num_threads(4)
    g=Grammar(STOI)
    out=RUN/"K4"
    rows=list(csv.DictReader((out/"probability_manifest.csv").open()))
    c=Counter()
    biggest=dict(teacher_probability=0.,sampled_logp=0.,jsd=0.,kv_inference=0.)
    reasons=Counter()
    watched=[]
    for row in rows:
        step=int(row["step"])
        p=HERE/row["file"]
        assert digest(p)==row["sha256"]
        m=read(out/"tapes"/f"step_{step:03d}.json")
        assert m["student_behavior_revision"]==step-1 and len(m["episode"])==PLAN["batch"]
        biggest["kv_inference"]=max(biggest["kv_inference"],m["cache_replay_max_error"])
        with np.load(p,allow_pickle=False) as x:
            xx=x["student_logits"]
            zx=x["teacher_logits"]
            L=x["legal"]
            drawn=x["sampled_ids"]
            offset=x["offsets"]
            assert int(row["positions"])==len(L)==len(xx)==len(zx)==len(drawn)==m["token_count"]
            assert offset[0]==0 and offset[-1]==len(L)
            a,b=torch.from_numpy(xx),torch.from_numpy(zx)
            legal=torch.from_numpy(L)
            q=teacher_logp(b,legal,TC)
            js=gkd(a,q,beta=PLAN["beta_teacher"])
            r=a/PLAN["sampling_temperature"]
            pa=filtered(r,PLAN["sampling_top_k"],PLAN["sampling_top_p"]).softmax(-1)
            sample=pa.gather(1,torch.from_numpy(drawn)[:,None]).flatten().log()
            assert torch.isfinite(sample).all() and torch.isfinite(js).all()
            biggest["teacher_probability"]=max(biggest["teacher_probability"],float(
                (q.exp()-torch.from_numpy(x["teacher_prob"])).abs().max()))
            biggest["sampled_logp"]=max(biggest["sampled_logp"],float(
                (sample-torch.from_numpy(x["student_sampling_logp"])).abs().max()))
            biggest["jsd"]=max(biggest["jsd"],float((js-torch.from_numpy(x["jsd"])).abs().max()))
            assert not x["teacher_prob"][~L].any()
            for i,epi in enumerate(m["episode"]):
                n=epi["n_supervised"]
                allowed_length=epi["valid_length"]
                assert allowed_length==len(epi["states"])
                assert n==offset[i+1]-offset[i]
                if epi["heldout_quarantine"]:
                    assert n==0
                else:
                    assert n==allowed_length
                s=Scan(g)
                for t,idx in enumerate(epi["ids"]):
                    legal_ids=s.legal(t)
                    assert legal_ids and s.record()==epi["states"][t]
                    if n:
                        assert idx==drawn[offset[i]+t]
                        assert np.flatnonzero(L[offset[i]+t]).tolist()==legal_ids
                    s.action(t,idx,legal_ids)
                    if s.first:
                        assert t==len(epi["ids"])-1 and s.legal(t+1) is None
                    if s.ended:
                        assert t==len(epi["ids"])-1 and idx==EOS
                assert s.first==epi["first_violation"] and s.ended==epi["legal_eos"]
                if epi["empty_at"] is not None:
                    assert s.legal(epi["empty_at"])==[]
                if s.first:
                    reasons[s.first["reason"]]+=1
                    if n:
                        assert not L[offset[i+1]-1,drawn[offset[i+1]-1]]
                    watched.append(s.first["position"])
            c.update(steps=1,positions=len(drawn),rollouts=m["rollouts"],violation=m["violation"],
                     empty=m["empty"],eos=m["eos"],quarantined=m["quarantine"])
    # Logp comparison includes native cache vs full replay; near top-p ties would be logged as support differences.
    assert biggest["teacher_probability"]<2e-6 and biggest["jsd"]<2e-6
    assert biggest["sampled_logp"]<3e-4 and biggest["kv_inference"]<2e-4
    info=read(out/"training.json")
    assert c["positions"]==info["tokens"] and c["steps"]==info["updates"] and c["rollouts"]==info["rollouts"]
    dump(DATA/"online_tape_audit.json",dict(passed=True,counts=c,max_errors=biggest,reasons=reasons,
        first_violation_position_quantiles=np.quantile(watched,[0,.25,.5,.75,1]).tolist() if watched else []))
    print(c,biggest,reasons,flush=True)


if __name__=="__main__":
    main()
