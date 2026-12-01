"""Audit the P45 archive and prove P46 identity, supervision and randomness contracts."""
import csv
import hashlib
import os
import subprocess
import time

import torch

from arch46 import Replica, loss
from data45 import batch, PLAN as OLD, VOCAB
from mtp45 import Architecture
from study46 import DATA, HERE, P45, PLAN, ROOT, START, START_SHA, data, dump, get, operations, roster, schedule, seed_value, sha
import numpy as np


def arch_test(val):
    rows=sorted(val,key=lambda r:len(r["ids"]))[:3]
    x,y,_,p,s,sw=batch(rows)
    ref=Architecture("M3K2").eval()
    init={seed:{} for seed in PLAN["seeds"]}
    baseline=ref(x,p,s).detach()
    for seed in init:
        torch.manual_seed(seed_value(seed))
        for a in ("M1","M2","M3"):
            m=Replica(a,seed).eval()
            n=sum(q.numel() for q in m.parameters())
            pred,heads,h=m(x,p,s,aux=True)
            assert torch.equal(baseline,pred)
            cutoff=x.shape[1]//2
            perturbed=x.clone()
            perturbed[:,cutoff:]=(perturbed[:,cutoff:]+3)%len(VOCAB)
            nxt2,future2,h2=m(perturbed,p,s,aux=True)
            errs=[float((i[:,:cutoff]-j[:,:cutoff]).abs().max().detach())
                  for i,j in zip((pred,h,*heads),(nxt2,h2,*future2),strict=True)]
            assert max(errs)<=1e-6
            total,terms=loss(m,x,y,p,s,sw)
            if a=="M3":
                assert len(heads)==1 and float(total)==float((terms[0]+terms[1])/2)
                if seed==42:
                    assert all(torch.equal(v, ref.state_dict()[k]) for k,v in m.state_dict().items())
                grads=torch.autograd.grad(terms[1],[m.base.tok_emb.weight,m.extra[0].attn.proj.weight],
                                          retain_graph=True)
                assert all(float(g.norm())>0 for g in grads)
            total.backward()
            assert all(torch.isfinite(z.grad).all() for z in m.parameters() if z.grad is not None)
            extra=[float(q.grad.norm()) for q in m.extra.parameters()]
            if extra:
                assert max(extra)>0
            b=hashlib.sha256()
            for parameter in m.extra.parameters():
                b.update(parameter.detach().numpy().tobytes())
            init[seed][a]=dict(params=n,extra_digest=b.hexdigest(),extra_gradient_norm_max=max(extra,default=0),
                              causality_error=max(errs),next_logits_bitwise=True)
    for seed in init:
        assert abs(init[seed]["M2"]["params"]-init[seed]["M3"]["params"])<=2
    for a in ("M2","M3"):
        assert len({s[a]["extra_digest"] for s in init.values()})==len(init)
    return init


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    subprocess.run(["sha256sum","--quiet","-c","config/prereg.sha256"],cwd=HERE,check=True)
    p45_index=dict(line.rstrip("\n").split("  ",1)[::-1]
                   for line in (P45/"SHA256SUMS").read_text().splitlines())
    assert sha(P45/"SHA256SUMS")=="9c380b3c99cc162404ce7c3329541921911c846b87065c805691c732a989de71"
    lock=data(P45/"data/source_lock.json")
    audit_files=["src/mtp45.py","src/train45.py","src/eval45.py","src/stats45.py","src/data45.py",
                 "src/env.sh","config/contract.md","config/pilot.json","data/schedule.npy","data/roster.json",
                 "reports/P45_decision.md","reports/P45_mtp_architecture.md","reports/P45_mtp_implementation_audit.md",
                 "reports/P45_training_curves.md","reports/P45_mtp_pilot_results.md","reports/P45_C0_C2_generation_results.md",
                 "reports/P45_diversity_analysis.md","reports/P45_compute_efficiency.md","reports/P45_novelty_audit.md",
                 "reports/P45_experiment_summary.csv","data/preflight.json","data/verification.json",
                 "data/base_gpu_receipt.json","data/k2_supporting_comparisons.json"]
    for a in ("M0","M1","M2","M3K2"):
        audit_files+= [f"runs/{a}/{d}/{fn}" for d in ("C0","C2")
                       for fn in ("outcomes.json","matching.json","distances.npz","decode_timing.json","cpu_timing.json")]
        audit_files.append(f"runs/{a}/receipt.json")
        if a!="M0":
            audit_files.extend(f"runs/{a}/{f}" for f in ("step_2000/model.pt","step_2000/identities.json","updates.jsonl"))
    for f in audit_files:
        assert sha(P45/f)==p45_index[f],f
        lock[str((P45/f).relative_to(ROOT))]=p45_index[f]
    assert sha(START)==START_SHA
    for f,h in lock.items():
        assert sha(ROOT/f)==h,f
    for key in ("batch","lr","betas","weight_decay","gradient_clip","target","long_tokens"):
        assert PLAN[key]==OLD[key],key
    assert PLAN["updates"]==max(OLD["stages"])
    old=[]
    with (P45/"reports/P45_experiment_summary.csv").open() as f:
        summary={(r["arm"],r["decode"]):r for r in csv.DictReader(f)}
    for a in ("M0","M1","M2","M3K2"):
        for d in ("C0","C2"):
            directory=P45/"runs"/a/d
            outcome=data(directory/"outcomes.json")
            potential=[r for r in outcome if r["eligible"] and r["eform_proxy"] is not None]
            z=dict(arm=a,decode=d,unique=sum(r["unique"] for r in outcome),
                   novel=sum(r["novel_unique"] for r in outcome),
                   proxy_mae=float(np.mean([abs(r["eform_proxy"]-PLAN["target"]) for r in potential])))
            dmat=np.load(directory/"distances.npz",allow_pickle=False)["p30"]
            z["geometry"]=float(dmat[np.triu_indices(len(dmat),1)].mean())
            timing=sum(data(directory/f)[k] for f,k in (
                ("decode_timing.json","seconds"),("cpu_timing.json","seconds"),("matching.json","matching_wall_s")))
            z["unique_min"]=60*z["unique"]/timing
            for metric in ("unique","novel","proxy_mae","geometry","unique_min"):
                assert np.isclose(z[metric],float(summary[a,d][metric])),(a,d,metric)
            old.append(z)
    train,val=map(get,("A_train","A_val"))
    with (ROOT/"experiments/P27_pretrain_transfer/data_manifest/A_test.csv").open() as f:
        test=list(csv.DictReader(f))
    assert list(map(len,(train,val,test)))==[1847,238,238]
    for f in ("environment/.venv/pyvenv.cfg","experiments/P38_token_level_diversity_attribution/src/geometry38.py",
               "experiments/P30_constrained_curriculum/src/pipeline30.py","experiments/P17_cross_attention/src/structure_eval.py"):
        path=ROOT/f
        if path.is_file():
            lock[f]=sha(path)
    dump(DATA/"source_lock.json",lock)
    ro=roster()
    dump(DATA/"roster.json",ro)
    dump(DATA/"operation_order.json",list(operations()))
    p45rng={r["rng"] for r in data(P45/"data/roster.json")}
    assert not {r["rng"] for rows in ro.values() for r in rows}&p45rng
    entries={}
    for seed in PLAN["seeds"]:
        seq=schedule(len(train),seed)
        if seed==42:
            assert np.array_equal(seq,np.load(P45/"data/schedule.npy",allow_pickle=False))
        p=DATA/f"schedule_{seed}.npy"
        np.save(p,seq,allow_pickle=False)
        nlabels=sum(len(train[i]["ids"])-1 for i in seq.flat)
        entries[str(seed)]=dict(sha=sha(p),effective_input_tokens=nlabels,future_labels_k2=nlabels-seq.size)
    assert len({r["sha"] for r in entries.values()})==3
    dump(DATA/"design_manifest.json",dict(split_sizes=[len(train),len(val),len(test)],schedules=entries,
             roster_sha=sha(DATA/"roster.json"),order_sha=sha(DATA/"operation_order.json")))
    init=arch_test(val)
    dump(DATA/"historical_p45_reconciliation.json",old)
    dump(DATA/"cpu_preflight.json",dict(status="PASS",seed_runs=init,shared_base_sha=START_SHA,
             source_identities=len(lock),p45_outcome_cells_verified=len(old)))
    print("CPU preflight PASS",jsonn(init),flush=True)


def jsonn(init):
    return {s:{a:k["params"] for a,k in part.items()} for s,part in init.items()}


if __name__=="__main__":
    main()
