"""Continue interrupted hosting of P46 without repeating any completed training arm."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import time

from gpu44 import snapshot
from study46 import DATA, HERE, PLAN, ROOT, START_SHA, data, dump, runpath, sha


def identity(path,seed,arm):
    receipt=data(path/"receipt.json")
    assert (receipt["arm"],receipt["seed"],receipt["init_sha"])==(arm,seed,START_SHA)
    steps=PLAN["smoke_updates"] if path.name=="smoke" else PLAN["updates"]
    assert steps==receipt["updates"]
    assert (path/"step_0"/"validation_rows.json").is_file()
    if path.name!="smoke":
        chosen=path/f"step_{steps}"
        lock=data(chosen/"identities.json")
        assert sha(chosen/"model.pt")==lock["model_sha"]
        assert sha(chosen/"optimizer.pt")==lock["optimizer_sha"]
    return receipt


def main(orphan):
    assert socket.gethostname()=="compute-1"
    for name in ("prereg","execution","train_entry","resume_entry"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{name}.sha256"],cwd=HERE,check=True)
    for path,want in data(DATA/"source_lock.json").items():
        assert sha(ROOT/path)==want,path
    original=data(DATA/"gpu_train_start.json")
    card=original["card"]
    uid=card["uuid"]
    while True:
        state=snapshot()
        current=next(x for x in state["cards"] if x["uuid"]==uid)
        users=[x["pid"] for x in state["processes"] if x["uuid"]==uid]
        if not users and current["used_mib"]<=1:
            break
        if users and users!=[orphan]:
            raise RuntimeError(f"GPU ownership changed during recovery: {current} {users}")
        if users:
            p=Path(f"/proc/{orphan}/cmdline")
            if p.exists():
                cmd=p.read_bytes().split(b"\0")
                assert cmd[-4:-1]==[b"formal",b"43",b"M1"] and cmd[-5].endswith(b"/P46_mtp_k2_replication/src/train46.py"),cmd
        if time.time()-original["wall_start"]>PLAN["gpu_cap_s"]:
            raise TimeoutError("P46 budget while waiting for original child")
        time.sleep(2)
    release_detected=time.time()
    recovered=release_detected-original["wall_start"]
    earlier=[]
    prior=[(42,"M1"),(42,"M2"),(42,"M3"),(43,"M1")]
    n=identity(HERE/"runs/smoke",42,"M3")
    earlier.append(dict(seed=42,arm="M3",smoke=True,process= n["pid"],internal_wall_s=n["wall_s"]))
    for s,a in prior:
        n=identity(runpath(s,a),s,a)
        earlier.append(dict(seed=s,arm=a,smoke=False,process=n["pid"],internal_wall_s=n["wall_s"]))
    assert earlier[-1]["process"]==orphan
    dump(DATA/"gpu_reattach.json",dict(initial=original,controller_return_code=143,orphan_pid=orphan,
          observed_idle_at=release_detected,prior_held_upper_s=recovered,verified_without_repeat=earlier,
          snapshot=state,reason="Original controlling execution session exited; active child completed independently."))
    # Nothing was claimed while checking the recovered identities.
    state=snapshot()
    current=next(x for x in state["cards"] if x["uuid"]==uid)
    assert current["used_mib"]<=1 and not current["util_pct"] and all(p["uuid"]!=uid for p in state["processes"])
    start=time.time()
    prelaunch=data(HERE/"logs/train_prelaunch_attempt1/gpu_train_receipt.json")["elapsed_s"]
    debt=recovered+prelaunch
    dump(DATA/"gpu_train_resume_start.json",dict(card=current,previous_wall_upper_s=debt,
             prelaunch_no_cuda_s=prelaunch,start_s=start,snapshot=state))
    env={**os.environ,"CUDA_VISIBLE_DEVICES":uid,"P46_GPU_START":str(start-debt)}
    done=list(earlier)
    status="STOP"
    pending=[(s,a) for s in PLAN["seeds"] for a in ("M1","M2","M3") if (s,a) not in prior]
    try:
        for s,a in pending:
            before=time.time()
            left=PLAN["gpu_cap_s"]-(before-start+debt)
            if left<=0:
                raise TimeoutError("P46 GPU limit reached")
            with (HERE/"logs"/f"train46_formal_{s}_{a}.log").open("x") as out:
                subprocess.run(["timeout","--signal=TERM","--kill-after=4",str(left),
                    sys.executable,"-u",str(HERE/"src/train46.py"),"formal",str(s),a],
                    cwd=HERE,env=env,check=True,stdout=out,stderr=subprocess.STDOUT)
            r=data(runpath(s,a)/"receipt.json")
            row=dict(seed=s,arm=a,smoke=False,process=r["pid"],internal_wall_s=r["wall_s"],
                     elapsed_stage_s=time.time()-before)
            done.append(row)
            print("P46 training complete",row,flush=True)
        status="PASS"
    except BaseException as err:
        dump(DATA/"gpu_train_failure.json",dict(reason=repr(err),done=done))
        raise
    finally:
        end=time.time()
        snap=snapshot()
        this=end-start
        dump(DATA/"gpu_train_receipt.json",dict(status=status,card=card,resumed_s=this,
             recovered_prior_held_upper_s=debt,elapsed_s=debt+this,total_s=debt+this,
             claimed_card_current_pids=[p for p in snap["processes"] if p["uuid"]==uid],
             exit_snapshot=snap,completed=done))


if __name__=="__main__":
    main(int(sys.argv[1]))
