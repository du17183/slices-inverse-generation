"""Rebuild only the post-training index after the observed bookkeeping failure."""
from common37 import DATA,RUN,HERE,PLAN,read,dump,digest,csv_out
import numpy as np

def main():
    f=read(DATA/"online_postrun_failure.json")
    assert "'csv_out' is not defined" in f["reason"]
    out=RUN/"K4"
    readback=read(out/"training.json")
    assert readback["updates"]==PLAN["updates"] and digest(out/"model.pt")==readback["model_sha"]
    index=[]
    exposure=[]
    for step in range(1,PLAN["updates"]+1):
        p=out/"tapes"/f"step_{step:03d}.npz"
        meta=read(p.with_suffix(".json"))
        assert meta["step"]==step and meta["student_behavior_revision"]==step-1
        assert len(meta["episode"])==PLAN["batch"]
        count=sum(r["n_supervised"] for r in meta["episode"])
        assert count==meta["token_count"]==readback["steps"][step-1]["token_count"]
        with np.load(p,allow_pickle=False) as a:
            assert a["offsets"][-1]==len(a["student_logits"])==len(a["sampled_ids"])==count
        index.append(dict(step=step,file=str(p.relative_to(HERE)),sha256=digest(p),positions=count))
        for r in meta["episode"]:
            exposure.append(dict(group=r["group"],system=r["system"],target=r["target"],n=r["n_supervised"]))
    assert len(exposure)==readback["rollouts"] and sum(r["n"] for r in exposure)==readback["tokens"]
    csv_out(out/"probability_manifest.csv",index)
    dump(DATA/"effective_online_exposure.json",exposure)
    dump(DATA/"online_postrun_recovery.json",dict(prior_gpu_s=f["held_s"],model_sha=readback["model_sha"],
        initial_sha=readback["initial_sha"],tokens=readback["tokens"],rollouts=len(exposure),
        probability_manifest_sha=digest(out/"probability_manifest.csv"),model_retrained=False,status="PASS"))
    print(f"Recovered {len(index)} tapes and {readback['tokens']} supervised exposures without model execution.")

if __name__=="__main__":
    main()
