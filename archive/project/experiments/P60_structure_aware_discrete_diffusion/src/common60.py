"""Identity and I/O for P60 only."""
import hashlib
import json
from pathlib import Path
import socket
import os

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXP=HERE.parent


def sha(path):
    code=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            code.update(block)
    return code.hexdigest()


def seed(*items):
    raw="P60-v1:"+":".join(map(str,items))
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8],"big") & ((1<<63)-1)


def dump(path,value):
    path=HERE/path
    tmp=path.with_suffix(path.suffix+".pending")
    with tmp.open("w") as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def load(path):
    return json.loads((HERE/path).read_text())


def require_gpu():
    if socket.gethostname().split(".")[0]!="compute-2":
        raise RuntimeError("GPU stages require compute-2")
    if os.environ.get("P60_PHYSICAL_GPU") not in {"0","5"} or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
        raise RuntimeError("Expose only one authorized physical GPU per process")
