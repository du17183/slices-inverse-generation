"""Replace the serial dispatcher after its current A1 end receipt, using only our child."""
import json
import os
from pathlib import Path
import signal
import time

root=Path(__file__).resolve().parents[1]
end=time.monotonic()+360
while not (root/"training/A1/done.json").exists():
    if time.monotonic()>=end:
        raise TimeoutError("A1 is not durably closed")
    time.sleep(.5)
led=root/"logs/gpu_budget.jsonl"
rows=[json.loads(x) for x in led.read_text().splitlines()]
opened=[r for r in rows if r["event"]=="start" and r["id"] not in {z["id"] for z in rows if z["event"]=="end"}]
if len(opened)!=1 or opened[0]["cmd"][-2:]!=["src/trainx.py","formal"]:
    raise RuntimeError("Exactly the known formal training dispatcher must be running")
events=[json.loads(x) for x in (root/"logs/gpu_observations.jsonl").read_text().splitlines()]
pid=next(r["pid"] for r in reversed(events) if r.get("event","").startswith("A1:"))
proc=Path("/proc")/str(pid)
assert proc.exists() and proc.joinpath("cwd").resolve()==root
assert [x.decode() for x in proc.joinpath("cmdline").read_bytes().split(b"\0") if x][-2:]==["src/trainx.py","formal"]
assert proc.stat().st_uid==os.getuid()
os.kill(pid,signal.SIGTERM)
print("P76-X serial child signalled after stable A1",pid,flush=True)
end=time.monotonic()+30
while True:
    rows=[json.loads(x) for x in led.read_text().splitlines()]
    done=[r for r in rows if r["event"]=="end" and r["id"]==opened[0]["id"]]
    if done:
        assert done[0]["status"]==-15
        break
    if time.monotonic()>=end:
        raise TimeoutError("Serial lease is not closed")
    time.sleep(.25)
rules=dict(reason="User permitted compute-2 5/6. A1 finished; subsequent arms assigned once; same config, weights, clock and RNG.",
           arms={"local":"A2","remote5":"A3","remote6":"A4"},train_caps_s={"local":2700,"remote5":2700,"remote6":2700},
           used_before_split_s=sum(r["wall_s"] for r in rows if r["event"]=="end"),
           planned_utc_s=time.time())
assert rules["used_before_split_s"]+sum(rules["train_caps_s"].values())<14400
path=root/"configs"/"parallel_leases.json"
path.write_text(json.dumps(rules,indent=2)+"\n")
