from common104 import *

paths = {"manifests/user_protocol.md","manifests/training_contract.json","manifests/P104_cpu_gate.json",
         "manifests/P104_generation_manifest.csv","manifests/rosters.json","data/P104_training_views_token_ids.json",
         "data/leakage.json","manifests/GPU_preflight.json","src/reva_training.py","src/runtime104.sh","src/equivalence_sampler.py"}
for s in (10401,10402,10403):
    paths.add(f"data/training_order_{s}.npy")
(M/"P104_preflight.sha256").write_text("".join(f"{sha(H/f)}  {f}\n" for f in sorted(paths)))
