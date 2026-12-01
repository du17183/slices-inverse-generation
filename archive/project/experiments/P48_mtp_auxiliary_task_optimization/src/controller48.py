"""Run admitted GPU phases sequentially and release the authorized card after each phase."""
import os
import subprocess
import sys
import time

from resources48 import guard, snapshot
from study48 import DATA, HERE, PLAN, RUNS, data, dump


def freeze_budget():
    train_s = max(data(RUNS/f"smoke_{arm}/receipt.json")["counts"]["step_s"] for arm in ("W1","W3"))
    sample_s = max(data(RUNS/f"smoke/{arm}/{dec}/decode_timing.json")["seconds"]
                   for arm in ("W1","W3") for dec in ("C0","C2"))
    projected = lambda n: 3*(train_s/24*(2+2*3)*2000 + sample_s/32*(10*300+22*n)) + 1800
    chosen = 500 if projected(500)<=PLAN["gpu_cap_s"] else 300
    if projected(chosen)>PLAN["gpu_cap_s"]:
        raise TimeoutError("P48 smoke forecast exceeds budget at either frozen scale")
    dump(DATA/"smoke_budget.json",dict(pilot_count=chosen,forecast_s=projected(chosen),hard_s=PLAN["gpu_cap_s"],
         forecast_500_s=projected(500),train_s_per_24=train_s,sample_s_per_32=sample_s,
         basis="3x active forecast and 1800 s reserve, worst case 3 gradient-surgery arms plus 2 fixed arms"))


def main(phase):
    phases=("B","C","pilot")
    assert phase in phases
    subprocess.run(["sha256sum","--quiet","-c","config/launch.sha256"],cwd=HERE,check=True)
    previous = [data(p) for prev in phases[:phases.index(phase)] if (p:=DATA/f"gpu_{prev}.json").is_file()]
    assert len(previous) == phases.index(phase) and all(r["status"]=="PASS" for r in previous)
    approval = data(DATA/"gpu_authorization.json")
    start=time.monotonic()
    cutoff=start+PLAN["gpu_cap_s"]-sum(r["held_s"] for r in previous)
    os.environ["CUDA_VISIBLE_DEVICES"]=approval["uuid"]
    os.environ["P48_GPU_DEADLINE"]=str(cutoff)
    target=DATA/f"gpu_{phase}.json"
    assert not target.exists()
    initial=None
    complete=[]
    status="STOP"

    def call(label, script, *args):
        guard(empty=True)
        left=cutoff-time.monotonic()-8
        if left<=0:
            raise TimeoutError("Insufficient P48 GPU budget")
        begin=time.monotonic()
        with (HERE/"logs"/f"gpu_{label}.log").open("x") as log:
            subprocess.run(["timeout","--signal=TERM","--kill-after=3",str(left),sys.executable,"-u",
                            str(HERE/"src"/script),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
        complete.append(dict(label=label,seconds=time.monotonic()-begin))
        print(label,"PASS",flush=True)

    try:
        initial=guard(empty=True)
        if phase=="B":
            for arm in ("W1","W3"):
                call(f"smoke_train_{arm}","train48.py",arm,"--smoke")
                call(f"smoke_sample_{arm}","sample48.py",arm,"smoke")
            freeze_budget()
            for arm in ("W1","W3"):
                call(f"train_{arm}","train48.py",arm)
            for arm in ("W0","W1","W2","W3","W4"):
                call(f"dev_{arm}","sample48.py",arm,"dev")
        elif phase=="C":
            assert (DATA/"dev_selection.json").is_file()
            call("diagnostic","diagnostics48.py")
        else:
            selection=data(DATA/"algorithm_selection.json")
            assert selection["algorithm"] in ("GP","S")
            for arm in selection["new_training"]:
                call(f"train_{arm}","train48.py",arm)
            for arm in selection["arms"]:
                call(f"pilot_{arm}","sample48.py",arm,"pilot")
        guard(empty=True)
        status="PASS"
    except Exception as exc:
        dump(DATA/f"gpu_{phase}_failure.json",dict(error=repr(exc),completed=complete))
        raise
    finally:
        final=snapshot()
        held=time.monotonic()-start if initial is not None else 0.
        dump(target,dict(phase=phase,status=status,held_s=held,initial=initial,final=final,completed=complete,
                         total_held_s=held+sum(r["held_s"] for r in previous)))


if __name__=="__main__":
    main(sys.argv[1])
