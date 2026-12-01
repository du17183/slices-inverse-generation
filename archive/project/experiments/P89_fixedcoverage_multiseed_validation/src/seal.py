"""Freeze stable evidence and verify the campaign closed its device contexts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os

from run_panel import TOP, TRACK, SEEDS, read, sha, dump
from results import evidence

LEDGER=TOP.parent/"P89_fixedcoverage_multiseed_validation/logs/shared_gpu_budget.json"


def main():
    ls=read(LEDGER)
    assert all(x["status"] is not None for x in ls)
    assert all((x["pid"] is None or str(x["pid"]) not in x["processes_after"]) for x in ls)
    total=sum(x["wall_s"] for x in ls)/3600
    assert total<=8
    led=[x for x in ls if x["track"]==TRACK]
    dump(TOP/"manifests/campaign_accounting.json",dict(total_gpu_hours=total,
         track_gpu_hours=sum(x["wall_s"] for x in led)/3600,hard_gpu_hours=8,
         campaign_reservations=len(ls),track_reservations=len(led),gpu_contexts_released=True,
         cards=sorted({x["uuid"] for x in led}),failures=[x for x in led if x["status"]]))
    for seed in SEEDS[TRACK]:
        run=TOP/"runs"/str(seed)
        for phase in ("dev","test","c0"):
            conf=read(run/phase/"configs/cases.json")
            exe=read(run/phase/"configs/execution_lock.json")
            a=read(run/phase/"analysis/cpu_receipt.json")
            assert a["cases"]==len(conf) and a["n_per_case"]==exe["requests_per_case"]
            d=read(run/phase/"reconstruction/formal_receipt.json")
            assert d["n"]==d["total"]==len(conf)*exe["requests_per_case"]
        checks=read(run/"manifests/upstream_sha.json")
        assert all(sha(Path(f)) == h for f,h in checks.items())
    def candidates():
        for home,dirs,names in os.walk(TOP):
            dirs[:]=sorted(x for x in dirs if x not in ("__pycache__","cache","tmp"))
            for name in sorted(names):
                if name not in ("SHA256SUMS","SHA256SUMS.partial") and not name.endswith((".partial",".lock")):
                    yield Path(home)/name
    files=list(candidates())
    assert len(files)>20
    warm=TOP/"runtime/evidence_hash_warmup.partial"
    memo={}
    if warm.is_file():
        for line in warm.read_text().splitlines():
            parts=line.split(" ",3)
            if len(parts)==4:
                digest,mtime,size,name=parts
                memo[name]=(digest,int(mtime),int(size))

    def reuse(path):
        key=str(path.relative_to(TOP))
        stat=path.stat()
        cached=memo.get(key)
        if cached and cached[1:]==(stat.st_mtime_ns,stat.st_size):
            return cached[0]
        return sha(path)

    with (TOP/"SHA256SUMS.partial").open("w") as out, ThreadPoolExecutor(max_workers=12) as pool:
        for file,h in zip(files,pool.map(reuse,files),strict=True):
            out.write(f"{h}  {file.relative_to(TOP)}\n")
    (TOP/"SHA256SUMS.partial").replace(TOP/"SHA256SUMS")
    print(TRACK,"sealed",len(files),"files,",total,"GPU·h combined",flush=True)


if __name__=="__main__":
    main()
