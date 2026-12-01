"""Complete independent grammar masks and historical source receipts without model calls."""
import importlib
import os
import socket
from pathlib import Path
import numpy as np
from common100 import *
from constraints import Grammar
from mask30 import Masks,Prefix
assert socket.gethostname()=="compute-2" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
vocab=read(M/"vocabulary.json")
g=Grammar(vocab)
f=Masks(g)
files=[]
for split in ("train","dev","test"):
    src=D/f"9301_PRA_{split}.npz"
    assert sha(src)==read(src.with_suffix(".json"))["output_sha256"]
    rr=read(M/f"{split}_rows.json")
    mat=[]
    for row in rr:
        st=Prefix(g)
        for t,gold in enumerate(row["ids"][1:]):
            allow=f.allowed_ids(st,415-t)
            if row["roles"][t] in (2,3):
                q=np.zeros(len(vocab),bool)
                q[np.asarray(allow)]=True
                assert q[gold]
                mat.append(q)
            st.append(g.itos[gold])
    z=np.asarray(mat)
    with np.load(src,allow_pickle=False) as a:
        slots=np.asarray([vocab[str(i)] for i in range(20)])
        assert np.array_equal(z[:,slots],a["legal"])
        assert np.array_equal(z.sum(1)-a["legal"].sum(1),a["nonendpoint"])
    out=M/f"full_C2_masks_{split}.npz"
    np.savez_compressed(out,mask=z)
    files.append(dict(split=split,positions=len(z),width=z.shape[1],sha256=sha(out),file=out.name,mixed_role=int((z.sum(1)>z[:,slots].sum(1)).sum())))
dump(M/"C2_mask_receipt.json",files)
paths=[
    P[92]/"src/models92.py",P[93]/"src/combination.py",P[93]/"src/diagnostics93.py",
    P[93]/"src/train93.py",P[93]/"reports/P93_protocol.md",P[45]/"src/data45.py",P[45]/"src/mtp45.py",
    P[17]/"src/train.py",ROOT/"scripts/baseline.py",ROOT/"p15_20261122/src/constraints.py",ROOT/"p15_20261122/src/infer.py",
    next(EXP.glob("P30_constrained_curriculum/src/mask30.py")),next(EXP.glob("P30_constrained_curriculum/src/sample30.py")),
    P[96]/"src/reconstruction_backend.py",P[96]/"reports/P96_final_decision.md",P[97]/"manifests/sampling_contract.json",
    P[98]/"reports/P98_final_decision.md",P[99]/"reports/P99_final_decision.md",
]
paths.extend(Path(x).resolve() for x in {s["model_source"] for p in D.glob("[0-9]*_*.json") for s in (read(p),)})
csvout(M/"source_hashes.csv",[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in sorted(set(paths))])
print(files,flush=True)
