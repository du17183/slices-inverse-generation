"""Run one recorded allocator-only follow-up for each candidate with an initial OOM."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import math
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from core86 import AUTH, METHODS, OUT, dump, read, sha

def eligible(result):
    msg=result.get("reason","")
    return result.get("status")=="ENGINEERING BLOCKED" and "OutOfMemoryError" in msg and "16.00 GiB allowed" in msg

def pass_case(card,arm):
    folder=OUT/"candidates"/arm
    first=folder/"initial_16GiB_oom"
    retry=folder/"recovery"
    bench=OUT/"manifests"/f"benchmark_gpu{card}_{arm}.json"
    first.mkdir(exist_ok=False)
    retry.mkdir(exist_ok=False)
    for p in (bench,folder/"status.txt",folder/"smoke_gpu.log"):
        shutil.copyfile(p,first/p.name)
    permission=dict(scope="existing round 1 shared compute-2 cards 0 and 6",method=arm,card=card,
        initial_receipt=str(first/bench.name),initial_receipt_sha256=sha(first/bench.name),
        trainer_sha256=sha(OUT/"src/train86.py"),initial_lease_sha256=sha(OUT/"src/lease86.py"),
        max_allocator_GiB=32,min_remaining_headroom_GiB=32,checkpoint=None,round2_authorized=False)
    dump(retry/"execution_receipt.json",permission)
    def attempt(stage,cap):
        do=[sys.executable,"-u",str(OUT/"src/lease_recovery86.py"),str(card),str(cap),"retry_train86.py",stage,arm]
        with (retry/f"{stage}.log").open("x") as out:
            return subprocess.run(do,cwd=OUT,stdout=out,stderr=subprocess.STDOUT).returncode
    rc=attempt("benchmark",270)
    result=read(bench)["arms"][arm]
    if rc==0 and result["status"]=="PASS":
        cap=min(2200,max(380,math.ceil(200+1.9*result["update_wall_p90"]*2000)))
        rc=attempt("train",cap)
    ok=rc==0 and result["status"]=="PASS" and (OUT/"training"/arm/"done.json").exists()
    status=("TRAINED" if ok else "ENGINEERING BLOCKED RECOVERY") + f" (16 GiB OOM preserved; exit={rc})"
    (folder/"status.txt").write_text(f"{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')} {status}\n")
    dump(retry/"result.json",dict(status=status,benchmark=result,trained=ok,lease_exit=rc))
    print("ALLOCATOR RECOVERY",arm,status,flush=True)

def _lane(card):
    for arm in METHODS[2:]:
        folder=OUT/"candidates"/arm
        file=OUT/"manifests"/f"benchmark_gpu{card}_{arm}.json"
        if AUTH["training_cards"][arm]!=card or not file.exists() or (folder/"recovery").exists():
            continue
        if eligible(read(file)["arms"][arm]):
            pass_case(card,arm)

def lane(card):
    with (OUT/"runtime"/f"recovery_card{card}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _lane(card)

def wait_for_first_lane(card,terminal):
    assert AUTH["training_cards"][terminal]==card
    receipt=OUT/"training"/terminal/"done.json"
    status=OUT/"candidates"/terminal/"status.txt"
    for _ in range(900):
        active=read(OUT/"logs/gpu_budget.json")
        busy=any(q["card"]==card and q["status"] is None for q in active)
        failed=status.is_file() and any(k in status.read_text() for k in ("ENGINEERING BLOCKED","EXECUTION STOP"))
        if not busy and (receipt.is_file() or failed):
            lane(card)
            return
        progress=OUT/"runtime/background_status.txt"
        if progress.is_file() and " STOP " in progress.read_text():
            raise RuntimeError("Production supervisor stopped")
        time.sleep(5)
    raise TimeoutError("Primary lane did not finish during the allotted watch window")

def run():
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lane,(0,6)))

if __name__=="__main__":
    if len(sys.argv)==3:
        wait_for_first_lane(int(sys.argv[1]),sys.argv[2])
    else:
        assert len(sys.argv)==1
        run()
