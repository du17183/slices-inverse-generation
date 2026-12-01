"""Evaluation-only completion from already finalized, budget-matched weights."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for path in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/path))
import slices.core
import generate
from datetime import datetime
import argparse
import torch

from constraints import Grammar
from gpu30 import GPU
from grpo_pilot34 import generate_test
from io34 import HERE,DATA,STOI,PLAN,B,read,rows,dump,digest
from model24 import load_m1
from pipeline30 import Pipeline,choose_cpus

def lock():
    run=HERE/"runs/grpo"
    t=read(run/"R3/training.json")
    d=read(run/"matched_budget.json")["totals"]
    r1=read(run/"R1/training.json")
    r2=read(run/"R2/training.json")
    old_log=(HERE/"logs/grpo_resource.log").read_text().strip().splitlines()
    assert "R2 validation generalization guard failed" in "\n".join(old_log)
    assert old_log[-1].endswith("GPU release snapshot")
    hours0=datetime.fromisoformat(old_log[0].split(" ",1)[0])
    hours1=datetime.fromisoformat(old_log[-1].split(" ",1)[0])
    prior=(hours1-hours0).total_seconds()+1
    telemetry=rows(HERE/"logs/grpo_gpu.csv")
    seed=PLAN["model_seed"]
    id0=read(DATA/"fresh_reward_gate.json")["weights"]
    assert digest(ROOT/id0["source"])==id0["sha256"]
    assert len({int(y["updates"]) for y in d.values()})==1
    assert len({int(y["tokens"]) for y in d.values()})==1
    assert len({int(y["rows"]) for y in d.values()})==1
    for key,receipt in (("R1",r1),("R2",r2)):
        assert all(receipt[k]==d[key][k] for k in ("updates","rows","tokens"))
    assert t["num_updates"]==d["R3"]["updates"] and t["totals"]==d["R3"]
    assert not any((run/f"R{j}"/"evaluation").exists() for j in range(4))
    sha={"R0":id0["sha256"],"R1":r1["parameters_sha"],"R2":r2["parameters_sha"],"R3":t["weights"]}
    for a in ("R1","R2","R3"):
        assert digest(run/a/"model.pt")==sha[a]
    sub={a:r["final_val_nll"]-r["baseline_val_nll"] for a,r in (("R1",r1),("R2",r2))}
    sub["R3"]=t["rounds"][-1]["validation_nll"]-t["baseline_val_nll"]
    assert sub["R2"]>B["nll_guard"] and sub["R3"]<=B["nll_guard"]
    dump(DATA/"grpo_eval_only_lock.json",dict(truth=sha,status="TRAINING_COMPLETE_R2_CONTROL_NLL_GUARD_FAIL",
          seed=seed,prior_host_interval_upper_s=prior,prior_last_gpu_telemetry_s=float(telemetry[-1]["seconds"]),
          uuid=telemetry[-1]["uuid"],optimizer_updates_allowed=0,old_guard=B["nll_guard"],
          deltas=sub,model_immutability=True,
          reason="R2 trained checkpoint and failure preserved; no re-fit and no threshold change. Finish matched read-only inference on all frozen arms."))
    print("Evaluation-only checkpoint and heldout guard validation PASS")

@torch.inference_mode()
def evaluate(uuid):
    b=HERE/"runs/grpo"
    k=read(DATA/"grpo_eval_only_lock.json")
    assert k["uuid"]==uuid and k["optimizer_updates_allowed"]==0
    gpu=GPU(uuid,HERE/"logs/grpo_eval_gpu.csv")
    p=None
    try:
        w=PLAN["gpu"]["workers"]
        p=Pipeline(HERE/"runtime/grpo_eval_only",w,PLAN["gpu"]["cpu_queue"],choose_cpus(0,w))
        g=Grammar(STOI)
        for arm,sha in k["truth"].items():
            gpu.validate()
            m,i=load_m1("eform",k["seed"])
            if arm!="R0":
                path=b/arm/"model.pt"
                assert digest(path)==sha
                m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
            else:
                assert i["sha256"]==sha
            m.eval().cuda()
            generate_test(m,g,p,gpu,b,arm,sha)
            if arm!="R0":
                assert digest(b/arm/"model.pt")==sha
            print("Read-only generation",arm,"complete",flush=True)
            del m
        gpu.validate()
        measured=gpu.elapsed()
        prev=k["prior_host_interval_upper_s"]
        assert measured+prev<=PLAN["gpu"]["grpo_seconds"]
        dump(DATA/"grpo_pilot_receipt.json",dict(uuid=uuid,held_s=measured+prev,evaluation_held_s=measured,
             prior_upper_s=prev,timing_convention="conservative first-run launch-to-release upper plus evaluation process measurement",
             cold_s=p.warm_seconds,truth=k["truth"],seed=k["seed"],completed=True,reference_guard="R2_FAIL_RECORDED"))
    finally:
        if p is not None:
            p.close()
        gpu.finish()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("lock","evaluate"))
    p.add_argument("--uuid")
    a=p.parse_args()
    lock() if a.mode=="lock" else evaluate(a.uuid)
