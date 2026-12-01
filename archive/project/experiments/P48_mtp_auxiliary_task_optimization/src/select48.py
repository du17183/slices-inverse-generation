"""Apply the frozen, pre-generation selection rules to actual diagnostic records."""
from collections import defaultdict
from statistics import mean, median

from study48 import DATA, HERE, data, dump


def main():
    dev=data(DATA/"dev_selection.json")
    diagnostics=data(DATA/"gradient_diagnostics.json")
    stages=defaultdict(list)
    for row in diagnostics["full_batch"]:
        stages[row["arm"],row["stage"]].append(row["metrics"])
    summary={}
    for (arm,step), rows in stages.items():
        assert len(rows)==32
        summary.setdefault(arm,{})[str(step)]={axis:dict(
            negative=mean(r[axis]["conflict"] for r in rows),harm=mean(r[axis]["main_joint_dot"]<0 for r in rows),
            median_ratio=median(r[axis]["ratio"] for r in rows),
            ratio_gt_one=mean(r[axis]["ratio"]>1 for r in rows),
            median_g1=median(r[axis]["main_l2"] for r in rows),
            median_g2=median(r[axis]["aux_l2"] for r in rows),
            median_weighted_g2=median(r[axis]["weighted_aux_l2"] for r in rows),
            median_cosine=median(r[axis]["cosine"] for r in rows if r[axis]["cosine"] is not None))
            for axis in rows[0] if axis!="exclusive_l2"}
    p=[s["trial"]["GP"]["delta"]-s["trial"]["standard"]["delta"] for s in diagnostics["isolated_actual_adamw_steps"]]
    w4=summary["W4"]
    complete4=len(w4)==5
    w4diag=[s["shared"] for s in w4.values()]
    gp=dict(five_phases=complete4,stable_conflict=sum(s["negative"]>=.25 for s in w4diag)>=2,
            first_order_harm=sum(s["harm"]>=.1 for s in w4diag)>=2,
            improves_actual_h1=mean(p)<=-.005 and mean(x<=0 for x in p)>=.75, fixed_tradeoff=dev["tradeoff"])
    score=diagnostics["validation"]
    difference=lambda step:score["W4"][str(step)]["nll"]["H1"]-score["W2"][str(step)]["nll"]["H1"]
    s=dict(early_advantage=min(difference(500),difference(1000))<=-.01, late_reversal=difference(2000)>=.01,
           early_future=score["W4"]["1000"]["nll"]["H2"]<score["W4"]["0"]["nll"]["H2"], fixed_tradeoff=dev["tradeoff"])
    alg="GP" if all(gp.values()) else "S" if all(s.values()) else None
    training={"GP":["Gate","Norm","GP"],"S":["Reverse","S"],None:[]}[alg]
    control={"GP":["Gate","Norm"],"S":["W2","Reverse"],None:[]}[alg]
    base=list(dict.fromkeys(["Frozen","W0","W4",dev["arm"],*control]+([alg] if alg else [])))
    if alg=="GP":
        base.append("GP_time")
    dump(DATA/"gradient_summary.json",dict(by_stage=summary, GP_vs_standard_independent_mean=mean(p),
         GP_vs_standard_not_worse=mean(x<=0 for x in p),h1_diff_W4_minus_W2={str(k):difference(k) for k in (500,1000,2000)}))
    dump(DATA/"algorithm_selection.json",dict(algorithm=alg,GP=gp,S=s,fixed=dev["arm"],
          new_training=training,mechanism_controls=control,arms=base,pilot_started=False))


if __name__ == "__main__":
    main()
