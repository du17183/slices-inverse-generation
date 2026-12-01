"""Recompute frozen checkpoint byte identities without loading any model."""
from concurrent.futures import ThreadPoolExecutor
from common103 import *
from collections import Counter

def evidence(key, path, expected):
    check = sha(path) if Path(path).exists() else None
    return {"model_or_asset": key, "path": str(path), "recorded_sha256": expected,
            "actual_sha256": check, "status": "MATCH" if check == expected else
            "MISSING" if check is None else "DIFFERENT"}

lock = read(auth(63, "manifests/input_lock.json"))
assets = [("P17-M1 eform", lock["initial"]["path"], lock["initial"]["sha"])]
for seed in (9301, 9302, 9303):
    saved = read(auth(93, f"runs/{seed}/test/configs/cases.json"))
    assets.extend((f"P93-{seed}-{name}", case["path"], case["sha256"])
                  for name, case in saved.items() if name.endswith("u2000"))
for split, info in lock["views"].items():
    assets.append((f"P62-view-cohort-{split}", info["path"], info["sha"]))
with ThreadPoolExecutor(max_workers=4) as pool:
    reports = list(pool.map(lambda row: evidence(*row), assets))
csvout(M / "P103_checkpoint_provenance.csv", reports)
assert not any(row["status"] == "DIFFERENT" for row in reports)
print(Counter(row["status"] for row in reports))
