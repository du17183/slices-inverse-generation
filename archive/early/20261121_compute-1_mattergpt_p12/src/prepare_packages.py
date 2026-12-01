"""Read installed Ubuntu package indexes to lock the exact official amd64 packages."""
import csv
import re
import subprocess as sp
from pathlib import Path

root=Path(__file__).resolve().parents[1]
log=(root/"audit/apt_simulation.txt").read_text()
rows=[]
for line in log.splitlines():
    m=re.match(r"Inst (\S+)(?: \[[^\]]+\])? \(([^ ]+)",line)
    if not m:
        continue
    name,version=m.groups()
    if name in {"libxnvctrl0","libhwloc-plugins","mpi-default-bin"}:
        continue
    data=sp.check_output(["apt-cache","show",f"{name}={version}"],text=True)
    f={a:b for s in data.splitlines() if ": " in s for a,b in [s.split(": ",1)]}
    filename=f["Filename"]
    assert filename.startswith("pool/") and len(f["SHA256"])==64
    rows.append((name,version,filename,f["Size"],f["SHA256"]))
with (root/"audit/package_lock.tsv").open("w") as file:
    writer=csv.writer(file,delimiter="\t",lineterminator="\n")
    writer.writerow(("package","version","index_file","bytes","sha256"))
    writer.writerows(rows)
assert len(rows)>=12
print("Pinned archive bytes",sum(int(r[3]) for r in rows))
