"""Fail-closed single-card binding and measured residency receipts."""
import csv
import io
import os
import subprocess
import time

from data44 import HERE, PLAN, ROOT, data, sha


def query(fields,selector):
    command=["nvidia-smi", f"--query-{selector}="+",".join(fields),"--format=csv,noheader,nounits"]
    raw=subprocess.run(command,check=True,capture_output=True,text=True,timeout=10).stdout
    return [[x.strip() for x in r] for r in csv.reader(io.StringIO(raw)) if r]


def snapshot():
    g=query(("index","uuid","name","memory.used","utilization.gpu"),"gpu")
    a=query(("gpu_uuid","pid","used_memory"),"compute-apps")
    return {"time":time.time(),"cards":[dict(index=int(i),uuid=u,name=n,used_mib=int(m),util_pct=int(v)) for i,u,n,m,v in g],
            "processes":[dict(uuid=u,pid=int(p),used_mib=int(m)) for u,p,m in a]}


def verify_inputs():
    subprocess.run(["sha256sum","--quiet","-c","config/prereg.sha256"],cwd=HERE,check=True)
    subprocess.run(["sha256sum","--quiet","-c","config/execution.sha256"],cwd=HERE,check=True)
    assert data(HERE/"data/preflight.json")["status"]=="PASS"
    assert data(HERE/"data/p43_cpu_replay.json")["status"]=="BITWISE_SUMMARY_MATCH"
    inputs=data(HERE/"data/source_lock.json")
    for path,digest in inputs.items():
        assert sha(ROOT/path)==digest,path


class Resource:
    def __init__(self):
        self.uuid=os.environ["P44_GPU_UUID"]
        self.start=float(os.environ["P44_START"])
        self.last=None

    def elapsed(self):
        return time.time()-self.start

    def check(self,require_empty=False):
        if self.elapsed()>=PLAN["held_seconds_cap"]:
            raise TimeoutError("P44 single-H20 cumulative wall bound")
        snap=snapshot()
        gpu=next(item for item in snap["cards"] if item["uuid"]==self.uuid)
        foreign=[r for r in snap["processes"] if r["uuid"]==self.uuid and
                 (require_empty or r["pid"]!=os.getpid())]
        if foreign or (require_empty and gpu["used_mib"]>1) or gpu["name"]!="NVIDIA H20":
            raise RuntimeError(f"P44 GPU resource conflict {gpu} {foreign}")
        self.last={"time":snap["time"],**gpu,"elapsed_s":self.elapsed()}
        return self.last
