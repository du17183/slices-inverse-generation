from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
import subprocess

from common90 import *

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
       ("reconstruction","reconstruction/formal_receipt.json",sys.executable),("alignn","evaluators/receipt_90.json",os.environ["ALIGNN_PY"])):
        if not (root/file).exists():
            jobs.append(proc(["src/cpu90.py",module,name],f"{name}_{module}.log",exe))
    def lane(card):
        todo=[key for key,c in config.items() if c["card"]==card and not (root/"generation"/key/"done.json").exists()]
        if not todo:
            return 0
        return proc(["src/lease90.py",str(card),str(limit),"generate",name],f"{name}_gpu{card}.log").wait()
    with ThreadPoolExecutor(max_workers=2) as pool:
        status=list(pool.map(lane,(0,6)))
    if any(status):
        for j in jobs:
            if j.poll() is None:
                j.terminate()
        raise RuntimeError((name,status))
    for j in jobs:
        assert j.wait()==0,(name,j.returncode)
    assert proc(["src/cpu90.py","statistics",name],f"{name}_statistics.log").wait()==0

def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    for name,limit in (("dev",3900),("test",1600),("budget",1700),("c0",850)):
        assert proc(["src/panels90.py",name],f"{name}_freeze.log").wait()==0
        if name=="test":
            diag=proc(["src/diagnostics90.py"],"diagnostics.log")
        phase(name,limit)
    state("statistics_and_release")
    rc=diag.wait()
    dump(D/"mechanism_job_receipt.json",dict(exit=rc))
    assert proc(["src/report90.py"],"report.log").wait()==0
    state("complete")
    assert proc(["src/seal90.py"],"seal.log").wait()==0

if __name__=="__main__":
    try:
        run()
    except Exception:
        state("STOP")
        raise
