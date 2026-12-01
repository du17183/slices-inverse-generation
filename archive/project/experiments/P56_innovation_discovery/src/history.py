"""Inventory and hash the historical reports, implementation and resource evidence."""
import csv
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OUT=HERE/"historical_audit"

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def categorise(p):
    a=p.name.lower()
    if a in ("sha256sums","cpu_sha256sums") or a.endswith(".sha256") or a=="source_lock.json": return "hash"
    if a=="readme.md": return "readme"
    if a.endswith(".py") or a.endswith(".sh") or a.endswith(".cpp"):return "source"
    if a.endswith(".csv") and ("summary" in a or "source_version" in a or "budget" in a):return "table"
    if a.endswith(".md") and "decision" in a:return "decision"
    if a.endswith(".md"):return "mechanism"
    if re.search(r"resource|gpu|runtime|budget|receipt|identity|provenance|compute|timing",a):return "resource"

def read(stage,path):
    include=[]
    for p in path.iterdir():
        if p.is_file():include.append(p)
    for d in ("reports","src","scripts","config","data","logs"):
        if (path/d).is_dir():
            include.extend(p for p in (path/d).iterdir() if p.is_file())
    out=[]
    for p in sorted(set(include)):
        kind=categorise(p)
        if not kind or p.stat().st_size>30_000_000:continue
        if stage=="P14" and kind=="source" and (p.parent.name!="scripts"):continue
        if kind=="mechanism" and "protocol" in p.name.lower():continue
        text=p.read_text(errors="replace")
        matches=[]
        if kind in ("decision","mechanism","resource","readme","table"):
            for i,l in enumerate(text.splitlines(),1):
                if kind=="decision" and (i<=20 or any(v in l for v in ("STOP","BLOCKED","通过","FAIL"))):
                    matches.append((i,l[:230]))
                elif kind!="decision" and (i<=3 or re.search("GPU·h|gpu_hours|bootstrap|seed|STOP|FAIL",l,re.I) and len(matches)<8):
                    matches.append((i,l[:230]))
            matches=matches[:40]
        elif kind=="source":
            matches=[(i,s[:180]) for i,s in enumerate(text.splitlines(),1) if re.search(r"^(def |class |export )",s)][:28]
        out.append(dict(stage=stage,kind=kind,path=str(p.relative_to(ROOT)),sha256=digest(p),bytes=p.stat().st_size,
                        lines=text.count("\n"),evidence=matches))
    return out

def main():
    dirs=[("P14",ROOT),("P15",ROOT/"p15_20261122")]+[(d.name.split("_")[0],d) for d in sorted((ROOT/"experiments").glob("P[1-5][0-9]_*")) if d!=HERE]
    allrows=[]
    for stage,d in dirs:
        entries=read(stage,d)
        if stage=="P14":
            entries.extend(read(stage,ROOT/"experiments/baseline_joint_seed42"))
        allrows.extend(entries)
    (OUT/"source_extracts.json").write_text(json.dumps(allrows,ensure_ascii=False,indent=1)+"\n")
    with (OUT/"input_manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0])[:-1]);w.writeheader()
        w.writerows({a:b for a,b in row.items() if a!="evidence"} for row in allrows)
    print(len(allrows),len(set(x["stage"] for x in allrows)))
if __name__=="__main__":main()
