"""Pilot validation point estimates and paired Crystal Group confidence intervals."""
import csv

import numpy as np

from common24 import HERE, read, write

CFG=read(HERE/"configs/design.json")
ARMS=CFG["arms"]
SEED=CFG["seed"]


def paired(left,right,metric):
    assert [x["crystal_group"] for x in left] == [x["crystal_group"] for x in right]
    a,b = (np.asarray([row[metric] for row in x])[:,:2] for x in (left,right))
    assert np.array_equal(a[:,1],b[:,1])
    positive=a[:,1]>0
    a,b=a[positive],b[positive]
    delta=a[:,0]-b[:,0]
    rng=np.random.default_rng(CFG["bootstrap"]["seed"])
    idx=rng.integers(len(delta),size=(CFG["bootstrap"]["reps"],len(delta)))
    ci=np.percentile(delta[idx].sum(1)/a[idx,1].sum(1),[2.5,97.5])
    return dict(estimate=float(delta.sum()/a[:,1].sum()),interval=ci.tolist(),groups=len(delta),tokens=int(a[:,1].sum()))


def main():
    runs={}
    final={}
    for arm in ARMS:
        directory=HERE/"runs"/str(SEED)/arm
        run=read(directory/"training.json")
        p=directory/f"validation_{run['steps']:03}.json"
        runs[arm]=run
        final[arm]=read(p)
    contrasts={arm:{metric:paired(final["I2"]["groups"],final[arm]["groups"],metric)
                   for metric in final["I2"]["metrics"]} for arm in ARMS if arm!="I2"}
    spec=CFG["pilot"]
    gate={arm:dict(long_point=c["long"]["estimate"]<=-spec["min_long_nll_gain"],
                   long_ci=c["long"]["interval"][1]<0,
                   full=c["full"]["estimate"]<=spec["max_full_nll_increase"],
                   eos=c["eos"]["estimate"]<=spec["max_eos_nll_increase"])
      for arm,c in contrasts.items() if arm in ("I0","I1")}
    moved=runs["I2"]["final"]["full_span_updates"]>=CFG["check_interval"]
    result=dict(seed=SEED,contrasts=contrasts,validation_gate=gate,reached_full_span=moved,
                eligible=moved and all(all(a.values()) for a in gate.values()))
    write(HERE/"data/teacher_forced_comparison.json",result)
    fields=["arm","step","metric","nll","ppl","accuracy","tokens","prefix_ratio","supervised_tokens",
            "target_positions","real_forward_tokens","all_forward_positions","sample_exposures","gpu_train_s"]
    with (HERE/"data/validation_curve.csv").open("x") as handle:
        writer=csv.writer(handle)
        writer.writerow(fields)
        for arm,run in runs.items():
            for snapshot in run["history"]:
                for metric, value in snapshot["metrics"].items():
                    writer.writerow([arm,snapshot["step"],metric,value["nll"],value["ppl"],value["accuracy"],value["tokens"],
                                   snapshot["prefix_tenths"]/10,snapshot["real_supervised_tokens"],snapshot["target_tokens"],
                                   snapshot["real_forward_tokens"],snapshot["forward_positions"],snapshot["sample_exposures"],snapshot["train_s"]])
    print(result,flush=True)


if __name__=="__main__":
    main()
