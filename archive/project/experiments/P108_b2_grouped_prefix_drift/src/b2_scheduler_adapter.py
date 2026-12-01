import importlib
from pathlib import Path
from common108 import *

def validate_engine_sources():
    p=stage(107)
    lock=p/"manifests/P107_scheduler_manifest.csv"
    verified=[]
    for row in rows(lock):
        f=Path(row["path"])
        if not f.is_file() or sha(f)!=row["sha256"]:
            raise RuntimeError(f"Frozen P107 source identity mismatch: {f}")
        verified.append((str(f),row["sha256"]))
    allowed={"benchmark":"src/benchmark.py","continuous_batching":"src/continuous_batching.py",
             "kv_cache_compaction":"src/kv_cache_compaction.py","request_state_manager":"src/request_state_manager.py"}
    for module,expected in allowed.items():
        real=Path(importlib.util.find_spec(module).origin).resolve()
        if real!=(p/expected).resolve():raise RuntimeError(f"Shadowed frozen component: {module} -> {real}")
    return verified

