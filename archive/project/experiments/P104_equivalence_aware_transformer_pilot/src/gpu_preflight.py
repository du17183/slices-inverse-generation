"""Read-only GPU inventory on the authorized host, before CUDA."""
import csv
import socket
import subprocess
import sys
import shutil
from pathlib import Path
from common104 import *

def out(argv):
    return subprocess.check_output(argv, text=True)

assert socket.gethostname().split(".")[0]=="compute-2"
assert load(M/"P104_cpu_gate.json")["status"]=="PASS_MAIN_ARMS"
d = H/"logs"/"compute-2_preflight"
d.mkdir(exist_ok=True)
for name,cmd in (("hostname",["hostname"]),("gpu_inventory",["nvidia-smi"]),("gpu_topology",["nvidia-smi","-L"]),
                 ("gpu_processes",["nvidia-smi","pmon","-c","1"]),("cpu",["lscpu"]),("ram",["free","-h"]),
                 ("disk",["df","-h",str(H)])):
    (d/f"{name}.txt").write_text(out(cmd))
csvGPU=out(["nvidia-smi","--query-gpu=index,uuid,name,memory.free,memory.total","--format=csv,noheader,nounits"])
rows_gpu=[[x.strip() for x in line] for line in csv.reader(csvGPU.splitlines())]
cards={index:dict(uuid=uuid,name=name,free_MiB=int(free),total_MiB=int(total))
       for index,uuid,name,free,total in rows_gpu if index in ("0","6")}
assert set(cards)=={"0","6"} and all("H20" in r["name"] for r in cards.values())
assert all(r["free_MiB"]>=18000 for r in cards.values()), cards
assert shutil.disk_usage(H).free > 32 * 1024**3
save(M/"GPU_preflight.json",dict(host="compute-2",cards=cards,shared=True,phase="smoke",GPU_total_sec=7200,
                                 memory_free_guard_MiB=18000))
