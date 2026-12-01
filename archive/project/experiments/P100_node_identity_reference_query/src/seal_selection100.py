"""Select using development metrics only; freeze all held-out comparisons."""
import sys
import time
from common100 import *
from reference100 import BASE_VARIANTS,CONTROLS

mode=sys.argv[1]
assert mode in ("gate","lock")
history={(s,v):read(D/f"head_{s}_{v}.json") for s in SEEDS for v in BASE_VARIANTS}
stats=[]
for v in ("NIAM","RCRQ"):
    for s in SEEDS:
        c=history[(s,v)]["metrics"]["pointer"]
        b=history[(s,"B0")]["metrics"]["pointer"]
        p=history[(s,CONTROLS[v])]["metrics"]["pointer"]
        stats.append(dict(seed=s,variant=v,nll_vs_b0=c["nll"]-b["nll"],nll_vs_control=c["nll"]-p["nll"],
                          top1_vs_b0=c["top1"]-b["top1"],top1_vs_control=c["top1"]-p["top1"]))
checks={v:all(r["nll_vs_b0"]<0 and r["nll_vs_control"]<0 for r in stats if r["variant"]==v) and
        sum(r["top1_vs_b0"]>0 for r in stats if r["variant"]==v)>=2 for v in ("NIAM","RCRQ")}
if mode=="gate":
    dump(M/"combined_gate.json",dict(admitted=all(checks.values()),per_candidate=checks,dev_effects=stats,seen_test=False))
    print(read(M/"combined_gate.json"),flush=True)
else:
    admitted=read(M/"combined_gate.json")["admitted"]
    variants=BASE_VARIANTS+(("ICRA","ICRA_Control") if admitted else ())
    for s in SEEDS:
        for v in variants[len(BASE_VARIANTS):]:
            history[(s,v)]=read(D/f"head_{s}_{v}.json")
    sel={}
    for s in SEEDS:
        for v in variants:
            record=history[(s,v)]
            assert sha(HOME/record["checkpoint"])==record["checkpoint_sha256"]
            sel[f"{s}_{v}"]={k:record[k] for k in ("checkpoint","checkpoint_sha256","selected_alpha")}
        for arm in ("PRA","PRA-K2"):
            rr=[r for r in rows(M/"development_original_alpha.csv") if int(r["seed"])==s and r["arm"]==arm]
            nll=min(float(r["nll"]) for r in rr)
            sel[f"{s}_{arm}_Original"]=dict(selected_alpha=min(float(r["alpha"]) for r in rr if float(r["nll"])<=nll+1e-8))
    out=dict(variants=variants,models=sel,analysis_config_sha=sha(M/"analysis_config.json"),sealed_before_metrics_time_ns=time.time_ns(),
             test_used_for_selection=False)
    dump(M/"heldout_lock.json",out)
    (M/"heldout_lock.sha256").write_text(sha(M/"heldout_lock.json")+"  manifests/heldout_lock.json\n")
    print("HELDOUT LOCK",len(variants),len(sel),flush=True)
