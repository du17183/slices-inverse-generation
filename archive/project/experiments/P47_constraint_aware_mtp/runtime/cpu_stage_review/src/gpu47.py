"""Run a sealed P47 single-GPU study when an exclusive H20 is available."""
import os
import socket
import subprocess
import sys
import time

from gpu44 import snapshot
from study47 import DATA, HERE, PLAN, ROOT, data, dump, root, sha


def free():
    s=snapshot()
    used={p["uuid"] for p in s["processes"]}
    cards=[x for x in s["cards"] if x["name"]=="NVIDIA H20" and x["used_mib"]<=1 and x["util_pct"]==0
           and x["uuid"] not in used]
    return s,sorted(cards,key=lambda x:(x["index"] not in (3,4),x["index"]))


def main():
    host=socket.gethostname()
    assert host in ("compute-1","compute-2"),host
    for manifest in ("prereg","execution"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{manifest}.sha256"],cwd=HERE,check=True)
    for file,h in data(DATA/"source_lock.json").items():
        assert sha(ROOT/file)==h,file
    assert data(DATA/"prefix_receipt.json")["status"]==data(DATA/"reference_receipt.json")["status"]=="PASS"
    assert all(data(DATA/f"{name}.json")["status"]=="PASS" for name in ("weight_summary","normalization_receipt","difficulty_receipt","cpu_final_proof"))
    assert data(DATA/"gradient_diagnostics.json")["models"]==["init","A2"]
    initial,candidates=free()
    if not candidates:
        stamp=DATA/f"occupied_{host}_{int(time.time())}.json"
        dump(stamp,initial)
        print("No exclusive H20",stamp,flush=True)
        sys.exit(20)
    card=candidates[0]
    start=time.time()
    end=start+PLAN["gpu_cap_s"]
    env={**os.environ,"CUDA_VISIBLE_DEVICES":card["uuid"],"P47_GPU_STOP_EPOCH":str(end)}
    env.pop("P47_CPU_REFERENCE",None)
    dump(DATA/"gpu_start.json",dict(host=host,card=card,snapshot=initial,start_s=start,cap_s=PLAN["gpu_cap_s"]))
    completed=[]
    status="STOP"
    def call(tag,program,*args):
        now=time.time()
        left=end-now
        if left<=0:
            raise TimeoutError("P47 GPU hard budget")
        with (HERE/"logs"/f"{tag}.log").open("x") as f:
            subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(left),sys.executable,
                "-u",str(HERE/"src"/program),*args],env=env,cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
        line=dict(tag=tag,program=program,elapsed_s=time.time()-now)
        completed.append(line)
        print(line,flush=True)
    try:
        call("smoke_train","train47.py","A6","--smoke")
        call("smoke_sample","sample47.py","A6","--smoke")
        smoke=root("engineering_smoke")
        roll=data(smoke/"receipt.json")["counts"]["step_s"]
        sample=sum(data(smoke/"sampling"/d/"decode_timing.json")["seconds"] for d in ("C0","C2"))
        forecast=1.5*(roll/24*2000*4+sample/64*8000)+600
        if forecast+time.time()-start>=PLAN["gpu_cap_s"]:
            raise TimeoutError("Training and sampling cannot be completed below P47 hard cap")
        dump(DATA/"pilot_budget.json",dict(status="PASS",reserved_request_per_cell=PLAN["gen_count"],
             bulk_forecast_s=forecast,train_smoke_active_s=roll,sample_64_s=sample,
             frozen_prior_formal_training=True,elapsed_preform=time.time()-start,cap=PLAN["gpu_cap_s"]))
        for arm in PLAN["trained"]:
            call(f"train_{arm}","train47.py",arm)
        call("post_diagnosis","diagnose47.py","post")
        for item in data(DATA/"operation_order.json"):
            a=item["arm"]
            call(f"sample_{a}","sample47.py",a)
        status="PASS"
    except BaseException as fail:
        dump(DATA/"gpu_failure.json",dict(reason=repr(fail),completed=completed))
        raise
    finally:
        final=snapshot()
        dump(DATA/"gpu_receipt.json",dict(status=status,host=host,card=card,elapsed_s=time.time()-start,
                  completed=completed,remaining_target_pids=[x for x in final["processes"] if x["uuid"]==card["uuid"]],
                  final=final))


if __name__=="__main__":
    main()
