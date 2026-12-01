"""Read and hash stable P89 evidence while P92 runs. The live joint ledger is excluded."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

from run_panel import TOP, sha

EXCLUDED={"logs/shared_gpu_budget.json","SHA256SUMS","manifests/campaign_accounting.json"}
SCRATCH=TOP/"runtime/evidence_hash_warmup.partial"

def paths():
    for home, dirs, names in os.walk(TOP):
        dirs[:]=sorted(x for x in dirs if x not in ("__pycache__","cache","tmp"))
        for name in sorted(names):
            if name.endswith((".partial",".lock")):
                continue
            path=Path(home)/name
            if str(path.relative_to(TOP)) not in EXCLUDED:
                yield path

def item(file):
    stat=file.stat()
    val=sha(file)
    post=file.stat()
    if (stat.st_mtime_ns,stat.st_size)!=(post.st_mtime_ns,post.st_size):
        return None
    return f"{val} {post.st_mtime_ns} {post.st_size} {file.relative_to(TOP)}\n"

if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=10) as pool, SCRATCH.open("w") as file:
        for n in pool.map(item,paths()):
            if n:
                file.write(n)
    print("P89 evidence hashes ready for the final joint lock")
