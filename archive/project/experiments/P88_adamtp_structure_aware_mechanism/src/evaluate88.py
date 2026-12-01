"""Combined two-card scheduler. CPU consumers resume from existing case receipts."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
import os

from common88 import *

def state(value):
    dump(ROOT/"runtime/evaluation_stage.json",dict(stage=value,wall_epoch=time.time()))
    print(value,flush=True)

def spawn(args,log,exe=sys.executable):
    with (ROOT/"logs"/log).open("a") as f:
        return subprocess.Popen([exe,"-u",*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)

def phase(name):
    verify(ROOT/"manifests"/f"{name}_freeze.sha256")
    root=ROOT/name
    conf=read(root/"configs/cases.json")
    if (root/"analysis/cpu_receipt.json").exists():
        return
    state(name)
    cpu=[]
    if not (root/"reconstruction/formal_receipt.json").exists():
        cpu.append(spawn(["src/cpu88.py","reconstruction",name],f"{name}_reconstruction.log"))
    if not (root/"evaluators/receipt_88.json").exists():
        cpu.append(spawn(["src/cpu88.py","alignn",name],f"{name}_alignn.log",os.environ["ALIGNN_PY"]))
    def generate(card):
        if all((root/"generation"/k/"done.json").exists() for k,v in conf.items() if v["card"]==card):
            return 0
        return spawn(["src/lease88.py",str(card),str(CAP[f"{name}_each_card"]),"generate",name],f"{name}_gpu{card}.log").wait()
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses=list(pool.map(generate,(0,6)))
    if any(statuses):
        for p in cpu:
            if p.poll() is None:
                p.terminate()
        raise RuntimeError((name,statuses))
    for p in cpu:
        assert p.wait()==0,(name,p.returncode)
    assert spawn(["src/cpu88.py","statistics",name],f"{name}_statistics.log").wait()==0
    assert (root/"analysis/cpu_receipt.json").exists()

def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    for name in ("dev", "test"):
        assert spawn(["src/panels88.py",name],f"{name}_freeze.log").wait()==0
        if name=="test":
            diagnostics=spawn(["src/diagnostics88.py"],"diagnostics.log")
        phase(name)
    state("cpu_diagnostics")
    assert diagnostics.wait()==0,"CPU held-out diagnostics failed"
    assert spawn(["src/report88.py"],"report.log").wait()==0,"Report failed"
    state("complete")
    assert spawn(["src/seal88.py"],"seal.log").wait()==0

if __name__=="__main__":
    try:
        run()
    except Exception:
        state("STOP")
        raise
