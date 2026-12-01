"""Audit frozen inputs and certify the only intervention before accessing CUDA."""
import time

import numpy as np
import torch

from common43 import splitpath
from data45 import START, START_SHA, VOCAB, get
from study46 import seed_value
from top50 import listnet, pad_targets as old_pad, probabilities, proximities
from common52 import DATA, DESIGN, HERE, P46, P48, P50, P51, PLAN, REPORT, ROOT, derived, digest, dump, load
from precision52 import first_distance, pad_targets, scores

def sealcheck(base, names, manifest="SHA256SUMS"):
    expected = dict((name,h) for h,name in (line.split("  ",1) for line in (base/manifest).read_text().splitlines()))
    result = {}
    for n in names:
        assert digest(base/n)==expected[n], (base,n)
        result[str((base/n).relative_to(ROOT))] = expected[n]
    return result

def targets(split):
    rows=get(split)
    now=time.monotonic()
    distances=[first_distance(r["ids"][1:],len(VOCAB),PLAN["top_window"]) for r in rows]
    elapsed=time.monotonic()-now
    fp16=[]; fp32=[]; timings={}
    for kind, dtype, dest in (("T0",np.float16,fp16),("T1",np.float32,fp32)):
        start=time.monotonic()
        dest.extend(scores(d,4096,dtype) for d in distances)
        timings[kind]=time.monotonic()-start
    starts=np.r_[0,np.cumsum([len(x) for x in distances])]
    ref=np.load(P51/f"data/TOP_{split}_targets.npz", allow_pickle=False)
    d16,d32=np.concatenate(fp16),np.concatenate(fp32)
    fd=np.concatenate(distances)
    assert np.array_equal(fd,ref["first_distance"]) and np.array_equal(d16,ref["v0_fp16"]) and np.array_equal(d32,ref["v1_fp32"])
    assert len(ref["labels"])==len(d16) and np.array_equal(ref["labels"],np.concatenate([r["ids"][1:] for r in rows]))
    archived=[proximities(r["ids"][1:],len(VOCAB),4096) for r in rows]
    assert all(np.array_equal(a,b) for a,b in zip(fp16,archived,strict=True))
    assert np.array_equal(np.isfinite(d16),np.isfinite(d32)) and np.array_equal(np.isfinite(d32),fd>=0)
    top_ties=lambda x: int(np.count_nonzero((x==x.max(1,keepdims=True)).sum(1)>1))
    for tensor in (d16,d32):
        assert not np.isnan(tensor).any() and not np.isposinf(tensor).any()
        for piece in np.array_split(tensor,32):
            np.testing.assert_allclose(probabilities(torch.from_numpy(piece)).sum(-1).numpy(),1,atol=4e-7)
    path=DATA/f"targets_{split}.npz"
    np.savez_compressed(path, offsets=starts, d=fd.astype(np.int16), fp16=d16, fp32=d32, labels=ref["labels"])
    dump(DATA/f"manifest_{split}.json",[{"group":r["group"],"valid":len(r["ids"])-1} for r in rows])
    return dict(positions=len(d16),rows=len(rows),ties_T0=top_ties(d16),ties_T1=top_ties(d32),
                natural_finite_ties=0,missing_entries=int((fd<0).sum()),distance_seconds=elapsed,
                cast_seconds=timings,sha256=digest(path),manifest_sha=digest(DATA/f"manifest_{split}.json"))

def test_boundaries():
    examples=([2,2,1,-100,6,10],[-100,-100],[3,5,3])
    for w in (1,2,4096):
        for a in examples:
            d=first_distance(a,8,w)
            ref=np.full_like(d,-1)
            for i in range(len(a)):
                for j,x in enumerate(a[i:i+w]):
                    if 0<=x<8 and ref[i,x]==-1: ref[i,x]=j
            assert np.array_equal(d,ref)
            fp16=scores(d,w,np.float16)
            fp32=scores(d,w,np.float32)
            assert np.array_equal(fp16,proximities(a,8,w))
            p=pad_targets([fp16],len(d)+2)
            t=pad_targets([fp32],len(d)+2)
            assert torch.equal(p,old_pad([fp16],len(d)+2))
            assert torch.equal(p.isfinite(),t.isfinite())
            for target in (p,t):
                logits=torch.linspace(-2,2,target.numel(),dtype=torch.float32).reshape(target.shape).requires_grad_()
                l=listnet(logits,target)
                l.backward()
                assert l.isfinite() and logits.grad.isfinite().all()
                assert not logits.grad[~target.isfinite().any(-1)].count_nonzero()
                valid=target.isfinite().any(-1)
                assert torch.allclose(probabilities(target).sum(-1),valid.float(),atol=4e-7)
    return len(examples)*3

def main():
    file_hashes=sealcheck(P50,["src/top50.py","src/train50.py","src/sample50.py","config/plan.json",
        "runs/T4/receipt.json","runs/T4/step_2000/model.pt","runs/pilot/T4/C0/raw.json","runs/pilot/T4/C2/raw.json"])
    file_hashes.update(sealcheck(P51,["data/TOP_A_train_targets.npz","data/TOP_A_val_targets.npz","reports/P51_decision.md"]))
    pinned=P50/"TOP/source/SOURCE_SHA256SUMS"
    for line in pinned.read_text().splitlines():
        h,n=line.split("  ",1)
        if n.endswith((".ref","seq_to_top.py","seq_to_top_naive.py","listnet_loss.py")):
            assert digest(P50/n)==h
            file_hashes[str((P50/n).relative_to(ROOT))]=h
    targets_report={s:targets(s) for s in ("A_train","A_val")}
    assert (targets_report["A_train"]["positions"], targets_report["A_train"]["ties_T0"], targets_report["A_train"]["ties_T1"])==(267455,251575,0)
    n_cases=test_boundaries()
    assert digest(START)==START_SHA
    file_hashes[str(START.relative_to(ROOT))]=START_SHA
    for s in ("A_train","A_val"):
        path=splitpath(s)
        file_hashes[str(path.relative_to(ROOT))]=digest(path)
    controls={}
    meta={}
    old=load(P46/"data/design_manifest.json")["schedules"]
    w3path=P48/"runs/W3"
    for s in DESIGN["seeds"]:
        schedule=P46/f"data/schedule_{s}.npy"
        assert old[str(s)]["sha"]==digest(schedule)
        assert np.load(schedule).shape==(PLAN["updates"],PLAN["batch"])
        meta[str(s)]=dict(schedule=str(schedule.relative_to(ROOT)),schedule_sha=digest(schedule),
                          tokens=old[str(s)]["effective_input_tokens"],rng=seed_value(s))
        controls[str(s)]={"Frozen":dict(path=str(START.relative_to(ROOT)),sha256=START_SHA,step=0,train_seed=42)}
        for arm,folder in (("MLE",P46/f"runs/seed_{s}/M1"),("K2",P46/f"runs/seed_{s}/M3"),("W3",w3path)):
            state=load(folder/"receipt.json")
            control_seed=42 if arm=="W3" else s
            assert state["seed"]==control_seed and state["updates"]==2000
            assert state.get("init_sha",state.get("initial_sha"))==START_SHA
            assert state.get("data_order_sha",state.get("schedule_sha"))==old[str(control_seed)]["sha"]
            assert state["counts"]["input_tokens"]==old[str(control_seed)]["effective_input_tokens"]
            p=folder/"step_2000/model.pt"
            h=load(p.with_name("identities.json"))["model_sha"]
            assert digest(p)==h
            file_hashes[str(p.relative_to(ROOT))]=h
            controls[str(s)][arm]=dict(path=str(p.relative_to(ROOT)),sha256=h,step=2000,train_seed=control_seed)
    p50_roster=load(P50/"data/requests.json")
    used={r["rng"] for r in p50_roster}
    for rr in load(P46/"data/roster.json").values():
        used.update(r["rng"] for r in rr)
    for key in ("requests_dev.json","requests_pilot.json"):
        used.update(r["rng"] for r in load(P48/"data"/key))
    request_paths={}
    for s in DESIGN["seeds"]:
        seeds=[derived("generation",s,i)%2**32 for i in range(25)]
        assert len(set(seeds))==25 and not used.intersection(seeds)
        used.update(seeds)
        roster=[dict(r,rng=seeds[r["batch_id"]],request_id=f"P52-{s}-{i:04d}") for i,r in enumerate(p50_roster)]
        assert len(roster)==500 and len({r["crystal_group"] for r in roster})==50
        path=DATA/f"requests_{s}.json"
        dump(path,roster)
        request_paths[str(s)]=digest(path)
    dump(DATA/"frozen_inputs.json",dict(initial_sha=START_SHA,inputs=file_hashes,targets=targets_report,
         schedules=meta,controls=controls,requests=request_paths,protocol=digest(DATA/"protocol.md"),
         plan=digest(HERE/"config/design.json"),preregistered=digest(REPORT/"P52_preregistered_analysis.md"),
         boundary_cases=n_cases))
    print(targets_report, "numeric fixtures", n_cases, "three schedule receipts and controls verified",flush=True)

if __name__=="__main__":
    main()
