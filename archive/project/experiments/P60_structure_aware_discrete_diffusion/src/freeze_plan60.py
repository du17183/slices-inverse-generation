"""Convert benchmark to a single frozen training schedule."""
from common60 import HERE, dump, load, sha

bench=load("metrics/benchmark.json")
cfg=load("configs/benchmark.json")
assert bench["status"]=="PASS"
p95=bench["update_p95_s"]
feasible=int((cfg["train_hard_seconds"]*.80)/(1.5*p95))-cfg["conditioned_steps"]
steps=min(cfg["pretrain_max_steps"],(feasible//200)*200)
if steps<cfg["pretrain_min_steps"]:
    raise RuntimeError(f"Resource gate: {steps} unlabelled steps in budget, below minimum")
dump("configs/train_frozen.json",dict(unlabelled_steps=steps,conditioned_steps=cfg["conditioned_steps"],
    reserve_multiplier=1.5,target=-1.0,seed=42,benchmark_sha256=sha(HERE/"metrics/benchmark.json"),
    benchmark_config_sha256=sha(HERE/"configs/benchmark.json"),
    data_receipt_sha256=sha(HERE/"manifests/data_receipt.json")))
