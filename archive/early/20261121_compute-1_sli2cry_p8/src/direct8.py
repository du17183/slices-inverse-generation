"""Audit equal-restart comparison, branch behavior, and direct B2:B4 wall time."""
import numpy as np
from scipy.stats import binomtest

from common8 import P8,SPEC,Stage2,context_file,csvout,jsonl,read_json,seed_for,sources,write_json
from assess8 import stats
from hvp8 import Face


def main():
    src=sources()
    branch=[]
    for cohort in ("p6_48","p7_40","new_40"):
        folder=P8/("independent_hard_cases" if cohort=="new_40" else "paired_results")
        case={r["id"]:r["input"] for r in jsonl(context_file(cohort))}
        for trial in jsonl(folder/(cohort+"_traces.jsonl.gz")):
            arm=trial["arms"].get("B2")
            if not arm or arm["result"]["trace"].get("proposal") is None:
                continue
            r=arm["result"];a=r["trace"]["proposal"]
            cx=Stage2(case[trial["id"]],src[trial["id"]]["SLICES"])
            c=Face(cx,np.asarray(r["base_x"]))
            branch.append({"cohort":cohort,"id":trial["id"],"B2_accepted_final":r["accepted"],
                          "winning_start_same_branch":c.safe(np.asarray(a["x"])),
                          "winner_trial_delta":a.get("actual_delta")})
    csvout(P8/"statistics/B2_branch_audit.csv",branch)
    d=list(jsonl(P8/"independent_hard_cases/new_40_integrated.jsonl"))
    z=[r["arms"]["B2"]["wall_s"]/r["arms"]["B4"]["wall_s"] for r in d if
       r["arms"]["B2"]["status"]==r["arms"]["B4"]["status"]=="HANDOFF"]
    s=list(jsonl(P8/"paired_results/p6_48_arms.jsonl"))
    m=[r for r in s if r["id"]=="mp-998786"]
    write_json(P8/"statistics/direct_comparison.json",{
       "integrated_B2_wall_over_B4_new":stats(z,np.random.default_rng(SPEC["seed"])),
       "num_new_invoked_attempts_preserved":len(d),
       "B2_branch_audit":{"restarted":len(branch),"crossed":sum(not a["winning_start_same_branch"] for a in branch),
           "accepted_crossed":sum(a["B2_accepted_final"] and not a["winning_start_same_branch"] for a in branch)},
       "root_arms":{x["arm"]:{k:x.get(k) for k in ("native_f","periodic_A","stage2_wall_s","guard_pass","reference_match",
         "native_match","accepted_escape","escaped","converged","counts","fallback_reason")} for x in m}})
if __name__=="__main__":
    main()

