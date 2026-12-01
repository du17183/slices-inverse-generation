"""P57-B immutable parent identities and isolated run paths."""
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
P57=HERE.parent
EXP=P57.parent
ROOT=EXP.parent
P46=EXP/"P46_mtp_k2_replication"
P48=EXP/"P48_mtp_auxiliary_task_optimization"
CONFIG=HERE/"config/locked.json"
PLAN=json.loads(CONFIG.read_text())
RUNS=HERE/"runs"
DATA=HERE/"data"
ARMS=("A0","A1","A2","A3","A4","W3")
NEW=("A1","A2","A3")
HIST={
"A0":P46/"runs/seed_42/M3/step_2000/model.pt",
"W3":P48/"runs/W3/step_2000/model.pt",
}
INIT=DATA/"adapter_initial.pt"


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(mapping):
    h=sha256()
    for name,value in sorted(mapping.items()):
        h.update(name.encode())
        arr=value.detach().cpu().contiguous()
        h.update(str((tuple(arr.shape),arr.dtype)).encode())
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def dump(path,item):
    temp=path.with_name(path.name+".partial")
    with temp.open("w") as fh:
        json.dump(item,fh,ensure_ascii=False,allow_nan=False)
        fh.write("\n")
    temp.replace(path)
