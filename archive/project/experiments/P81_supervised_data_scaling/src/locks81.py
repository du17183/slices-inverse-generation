"""Record read-only identities of the historical runtime used by P81."""
import importlib.metadata as meta
from pathlib import Path

from common81 import OUT,ROOT,P26,P27,P65,P76,P79,P80,dump,sha
from data45 import START,START_SHA,STOI
import data45 as data_module
import genx,reconx,score77,train79,mtp45,constraints,reconstruct62,structure_eval,stats79,match79,graph65,predict76r

assert sha(START)==START_SHA
assert len(STOI)==183
mods=(data_module,genx,reconx,score77,train79,mtp45,constraints,reconstruct62,structure_eval,stats79,match79,graph65,predict76r)
files={str(Path(m.__file__).relative_to(ROOT)):sha(Path(m.__file__)) for m in mods}
for p in (P79/"configs/execution_lock.json",P26/"data/admission_contract.json",P65/"reference_library/reference_manifest.csv",
          P76/"provenance/evaluation_structures.jsonl",P80/"reports/P80_final_decision.md",ROOT/"data/splits/split_manifest_v2.json",P27/"data_manifest/A_train.csv"):
    files[str(p.relative_to(ROOT))]=sha(p)
packages={n:meta.version(n) for n in ("numpy","pymatgen","torch","scikit-learn","scipy","networkx")}
decision=P80/"reports/P80_final_decision.md"
s80=next(t for t in (P80/"SHA256SUMS").read_text().splitlines() if t.endswith("/P80_final_decision.md"))
assert sha(decision)==s80.split()[0]
info=dict(checkpoint=dict(path=str(START.relative_to(ROOT)),sha256=START_SHA),source_files=files,training_packages=packages,
          vocab_size=len(STOI),p80_stop_sha_verified=True)
dump(OUT/"manifests/frozen_runtime_identities.json",info)
print(info,flush=True)
