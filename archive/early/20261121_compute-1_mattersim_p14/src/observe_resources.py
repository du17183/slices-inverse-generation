"""Sample own worker RSS and CPU time, plus free host memory."""
import json
from pathlib import Path
import sys
import time

import psutil

name,*pids=sys.argv[1:]
out=Path(__file__).resolve().parents[1]/"performance"/f"{name}_cpu_monitor.jsonl"
with out.open("x",buffering=1) as f:
    while True:
        rows=[]
        for pid in map(int,pids):
            try:
                p=psutil.Process(pid)
                if p.status()==psutil.STATUS_ZOMBIE:
                    continue
                t=p.cpu_times()
                rows.append(dict(pid=pid,cpu_s=t.user+t.system,rss_B=p.memory_info().rss))
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
        f.write(json.dumps(dict(epoch=time.time(),own_processes=rows,
                               host_available_B=psutil.virtual_memory().available))+"\n")
        if not rows:
            break
        time.sleep(1)
