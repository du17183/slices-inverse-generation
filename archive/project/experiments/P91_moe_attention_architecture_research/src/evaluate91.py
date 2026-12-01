from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
import subprocess

from common91 import *

def state(value):
    dump(ROOT/"runtime/evaluation_stage.json",dict(stage=value,wall_epoch=time.time()))
    print(value,flush=True)

def proc(argv,file,exe=sys.executable):
    with (ROOT/"logs"/file).open("a") as stream:
        return subprocess.Popen([exe,"-u",*argv],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)

def phase(name,limit):
    root=ROOT/name
    config=read(root/"configs/cases.json")
    if (root/"analysis/cpu_receipt.json").exists():
        return
    state(name)
    jobs=[]
    for module,file,exe in (
       ("reconstruction","reconstruction/formal_receipt.json",sys.executable),("alignn","evaluators/receipt_91.json",os.environ["ALIGNN_PY"])):
        if not (root/file).exists():
            jobs.append(proc(["src/cpu91.py",module,name],f"{name}_{module}.log",exe))
    def lane(card):
        todo=[key for key,c in config.items() if c["card"]==card and not (root/"generation"/key/"done.json").exists()]
        if not todo:
            return 0
        return proc(["src/lease91.py",str(card),str(limit),"generate",name],f"{name}_gpu{card}.log").wait()
    with ThreadPoolExecutor(max_workers=2) as pool:
        status=list(pool.map(lane,(0,6)))
    if any(status):
        for j in jobs:
            if j.poll() is None:
                j.terminate()
        raise RuntimeError((name,status))
    for j in jobs:
        assert j.wait()==0,(name,j.returncode)
    assert proc(["src/cpu91.py","statistics",name],f"{name}_statistics.log").wait()==0

def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    for name,limit in (("dev",1950),("test",1300),("budget",1150),("c0",650)):
        assert proc(["src/panels91.py",name],f"{name}_freeze.log").wait()==0
        if name=="test":
            diag=proc(["src/diagnostics91.py"],"diagnostics.log")
        phase(name,limit)
    profile_path=D/"P91_cuda_profile_job.json"
    if not profile_path.exists():
        state("cuda_operator_profile")
        rc=proc(["src/lease91.py","0","420","probe"],"cuda_operator_profile.log").wait()
        dump(profile_path,dict(exit=rc))
    state("statistics_and_release")
    rc=diag.wait()
    dump(D/"mechanism_job_receipt.json",dict(exit=rc))
    assert proc(["src/report91.py"],"report.log").wait()==0
    state("complete")
    assert proc(["src/seal91.py"],"seal.log").wait()==0

if __name__=="__main__":
    try:
        run()
    except Exception:
        state("STOP")
        raise
