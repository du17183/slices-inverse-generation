"""Use shared-occupancy timings to protect the aggregate GPU cap before each stage."""
import argparse
from statistics import mean
from common52 import DATA, DESIGN, PLAN, P50, RUNS, dump, load
from gpu52 import previous_seconds

def run(phase):
    historical=load(P50/"data/TOP_gpu_receipt.json")["phases"]
    old_train=load(P50/"runs/T4/receipt.json")
    sample_seconds=mean(x["seconds"] for x in historical if x["label"].startswith("sample_"))
    factor={}
    estimated_train=0.
    for seed in (42,43):
        if phase=="before_train":
            r=[load(RUNS/"smoke"/str(seed)/arm/"receipt.json") for arm in ("T0","T1")]
            steps=mean(x["counts"]["step_s"]/x["updates"] for x in r)
            factor[seed]=steps/(old_train["counts"]["step_s"]/PLAN["updates"])
            expected=steps*PLAN["updates"]+60
            estimated_train+=expected*(4 if seed==42 else 2)
        elif phase=="after_train":
            r=[load(RUNS/"train"/str(seed)/arm/"receipt.json") for arm in ("T0","T1")]
            factor[seed]=mean(x["counts"]["step_s"] for x in r)/old_train["counts"]["step_s"]
    guess_by_seed={s:sample_seconds*max(1.25,factor.get(43 if s==43 else 42,1)*1.2) for s in DESIGN["seeds"]}
    if phase=="before_controls":
        hist={x["index"]:[] for x in load(DATA/"sample_result.json")["records"]}
        for x in load(DATA/"sample_result.json")["records"]:
            hist[x["index"]].append(x["held_s"])
        guess_by_seed={s:mean(hist[DESIGN["card_by_seed"][str(s)]])*1.15 for s in DESIGN["seeds"]}
    count=4 if phase=="before_controls" else 2
    forecast=previous_seconds()+estimated_train+count*sum(guess_by_seed.values())
    all_arm_forecast=forecast+(4*sum(guess_by_seed.values()) if phase!="before_controls" else 0)
    record=dict(phase=phase,spent=previous_seconds(),forecast_seconds=forecast,forecast_all_seconds=all_arm_forecast,
        cap_seconds=DESIGN["budget_gpu_seconds"],estimated_train_seconds=estimated_train,
        estimated_generation_seconds_per_arm=guess_by_seed,status="PASS" if forecast<=DESIGN["budget_gpu_seconds"] else "STOP")
    dump(DATA/f"estimate_{phase}.json",record)
    print(record,flush=True)
    if record["status"]!="PASS":
        raise SystemExit(1)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=["before_train","after_train","before_controls"])
    run(a.parse_args().phase)
