from common104 import *
from equivalence_sampler import SEEDS

out={}
for seed in SEEDS:
    results=[]
    for arm in ("MLE","REVA"):
        record=load(H/"checkpoints"/str(seed)/arm/"done.json")
        chosen=record["selected"]
        assert record["updates"]==625 and sha(Path(chosen["path"]))==chosen["sha256"]
        assert record["seed"]==seed and record["arm"]==arm
        results.append(record)
        kind=f"{seed}_{arm}"
        out[kind]=dict(kind=kind,arm=arm,training_seed=seed,method=arm,card=record["card"],
                       step=chosen["step"],path=chosen["path"],sha256=chosen["sha256"])
    left,right=results
    assert left["card"]==right["card"]
    for f in ("tokens","exposures"):
        assert left["totals"][f]==right["totals"][f]
    assert left["totals"]["views"]==0 and right["totals"]["views"]>0
save(M/"cases.json",out)
paths=[M/"cases.json",M/"P104_generation_manifest.csv",M/"rosters.json",M/"training_contract.json"]
(M/"P104_selected_model_lock.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(H)}\n" for p in paths))
