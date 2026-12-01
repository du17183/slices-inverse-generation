"""P61-C artifact I/O and identities."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parents[1]
E=H.parent
ROOT=E.parent
P60=E/"P60_structure_aware_discrete_diffusion"
A_SHA="255ba6b7ba3f53b73b5db9fbc19ef11fea4a2b3b129eef31a4ddbae8d65cd22c"
D_SHA="55b6e61a80290afebc3c1f7b6d44e11ace525a7dcfb9eca0dda4880c4a3877d5"
D_CKPT=P60/"checkpoints/conditioned_00560.pt"
A_CKPT=E/"P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt"


def digest(f):
    h=hashlib.sha256()
    with Path(f).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def seed(*xs):
    s="P61C-v1:"+":".join(map(str,xs))
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"big") & ((1<<63)-1)


def load(f):
    return json.loads((H/f).read_text())


def dump(f,x):
    path=H/f
    tmp=path.with_suffix(path.suffix+".pending")
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)
