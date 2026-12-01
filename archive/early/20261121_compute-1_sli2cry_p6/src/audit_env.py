"""Save process resource status and local source/environment identity."""
import csv
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

root=Path(os.environ["P6_ROOT"])
bank=Path(os.environ["P6_BANK"])
official=bank/"upstream"
p0=Path(os.environ["P6_P0"])
p5=root.parent/"20261121_compute-1_pgcd_p5"
def cmd(*arg):
    return subprocess.check_output(arg,text=True).strip()

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

manifest={}
def record(name,paths):
    manifest[name]=[
        {"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)} for p in paths
    ]
record("upstream", [official/"src/slices"/n for n in
                     ("core.py","relax_backends.py","tobascco_net.py","gfnff_helper.py",
                      "_vendor/gfnff/topology.py","_vendor/gfnff/libgfnff.so.0.1.1",
                      "_vendor/gfnff_extra/param_gfnff_legacy86.xtb")])
record("cohort_and_historical_setup", [p0/"amfr/profiling"/n for n in
                                      ("cohort.jsonl","full_stage12.jsonl","CPU_component_detail.jsonl")])
record("historical_seals", [p0/"FILES_SHA256SUMS",p5/"FILES_SHA256SUMS"])
with (root/"audit/git_manifest.json").open("x") as f:
    json.dump({"origin":cmd("git","-C",str(official),"remote","get-url","origin"),
     "tag":cmd("git","-C",str(official),"describe","--tags","--exact-match"),
     "head":cmd("git","-C",str(official),"rev-parse","HEAD"),"status":cmd("git","-C",str(official),"status","--short"),
     "sha":manifest},f,indent=2)
packages={}
for name in ("scipy","numpy","pymatgen","networkx","torch","jax","jaxlib","psutil"):
    try:
        packages[name]=md.version(name)
    except md.PackageNotFoundError:
        packages[name]=None
x=re.compile(r"sli2cry|gfnff|profile_stage2")
process=[l for l in cmd("ps","-eo","pid,user,pcpu,comm,args").splitlines()
         if x.search(l) and not any(word in l for word in ("src/audit_env.py","/bin/bash","python3 - <<"))]
d=shutil.disk_usage(root)
m=[l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemTotal:", "MemAvailable:"))]
with (root/"audit/environment.json").open("x") as f:
    json.dump({"host":platform.node(),"utc_local":cmd("date","-Iseconds"),"affinity_cores":len(os.sched_getaffinity(0)),
        "uptime":cmd("uptime"),"disk_bytes":{"total":d.total,"used":d.used,"free":d.free},
        "memory":m,"python":sys.version,"python_path":sys.executable,"package_versions":packages,
        "observed_slices_tasks":process,
        "environment":{k:os.environ[k] for k in ("CUDA_VISIBLE_DEVICES","SLICES_DEVICE","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","SLICES_VENDOR_GFNFF_PARAM_MODE")},
        "pre_execution_host_receipt":{"host":"compute-1","cpu":180,"load_1_5_15min":[34.89,35.02,34.77],"available_memory_tib":1.4,"disk_available_tib":966,
                                      "timestamp_local":"2026-11-21T14:02:28+08:00","prior_slices_tasks_observed":0,
                                      "prior_source":"pwd,nproc,uptime,free -h,df -h,ps (first tool output)"}
        },f,indent=2)

