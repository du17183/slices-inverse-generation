"""Sample only this study's already running MPI ranks, including a fallback CPU lower bound."""
import json
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
root = str(ROOT)
drivers = []
for p in psutil.process_iter(["name", "cmdline"]):
    try:
        cmd = p.info["cmdline"] or []
        if p.info["name"].startswith("python") and cmd[-1:] == ["src/workflow.py"] and p.cwd() == root:
            drivers.append(p)
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        continue
if len(drivers) != 1:
    raise RuntimeError(f"Expected one current P12 driver, found {len(drivers)}")
driver, = drivers
with (ROOT / "audit/agm_cpu_live.jsonl").open("x", buffering=1) as out:
    while driver.is_running() and driver.status() != psutil.STATUS_ZOMBIE:
        try:
            descendants = driver.children(recursive=True)
        except psutil.NoSuchProcess:
            break
        rows = []
        for child in descendants:
            try:
                cmd = child.cmdline()
                if (child.name() != "pw.x" or not cmd
                        or not cmd[-1].startswith(root + "/calculations/")):
                    continue
                cpu = child.cpu_times()
                rows.append(dict(task=Path(cmd[-1]).parent.name, pid=child.pid,
                                 create_time=child.create_time(), user_s=cpu.user, system_s=cpu.system,
                                 allowed_cpus=child.cpu_affinity(), rss_B=child.memory_info().rss))
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        out.write(json.dumps(dict(epoch=time.time(), ranks=rows,
                                  host_available_RAM_B=psutil.virtual_memory().available)) + "\n")
        time.sleep(5)
