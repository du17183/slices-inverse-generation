from pathlib import Path
import hashlib
import json
import csv

H=Path(__file__).resolve().parents[1]
EXP=H.parent
ROOT=EXP.parent
M=H/"manifests"
R=H/"reports"
T=H/"data"
P={n:next(EXP.glob(f"P{n}_*")) for n in (81,82,92,93,96)}
SEEDS=(9301,9302,9303)
ARMS=("MLE","K2","PRA","PRA-K2")
TARGETS=(-2.,-1.5,-1.,-.5)
CARDS={0:"GPU-REDACTED",6:"GPU-REDACTED"}
BATCH=20
N=200


def sha(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<22),b""):
            result.update(block)
    return result.hexdigest()


def uid(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str,("P97-20261129-paired-v1",*parts))).encode()).digest()[:8],"big")


def read(p):
    return json.loads(Path(p).read_bytes())


def dump(p, v):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+".partial")
    q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    q.replace(p)


def emit(p, a):
    a=list(a)
    p=Path(p)
    q=p.with_name(p.name+".partial")
    with q.open("w",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in a for k in r)))
        w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in a)
    q.replace(p)


def seal(p,paths):
    p.write_text("".join(f"{sha(q)}  {q}\n" for q in sorted(set(paths))))


def verify(p,base=H):
    for line in p.read_text().splitlines():
        v,q=line.split("  ",1)
        assert sha(base/q)==v,(p,q)


def cell_id(seed,arm,ti):
    return f"{seed}_{arm}_T{ti+1}"


def native_model(c):
    import torch
    from combination import build
    from data45 import START_SHA
    checkpoint=Path(c["path"])
    assert sha(checkpoint)==c["sha256"]
    obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert (obj["seed"],obj["arm"],obj["step"],obj["source_sha256"])==(c["training_seed"],c["method"],c["step"],START_SHA)
    m=build(c["method"],c["training_seed"])
    m.load_state_dict(obj["model"],strict=True)
    assert m.k==(2 if c["method"] in ("K2","PRA-K2") else 1)
    assert bool(getattr(m.base,"enabled",False))==(c["method"] in ("PRA","PRA-K2"))
    return m.base.eval()
