"""Read-only P76-X identity and frozen P77 sampling tape."""
import hashlib
import json
from pathlib import Path
import time
import os

OUT=Path(__file__).resolve().parents[1]
EXP=OUT.parent
OLD=EXP/"P76X_bsp_exploratory_pilot"
ARMS=("A1","A2","A3","A4")
CARDS={5:"GPU-REDACTED",6:"GPU-REDACTED"}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_hash(f)


def stream_hash(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(2**20),b""):
        h.update(block)
    return h.hexdigest()


def dump(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp.replace(p)


def deadline():
    if time.time()>=float(os.environ["P76X_DEADLINE_EPOCH"]):
        raise TimeoutError("P77 GPU lease deadline")


def checkpoint(arm,step):
    return OLD/"training"/arm/f"step_{step}.pt"


def identities():
    path=OLD/"SHA256SUMS"
    stuff={n.removeprefix("./"):h for h,n in (s.split(maxsplit=1) for s in path.read_text().splitlines())}
    return stuff


def data():
    return read(OUT/"manifests/request_tape.json")


def cases(step):
    return [f"{a}s{step:04}" for a in ARMS]


def prepare():
    frozen=identities()
    lock=read(OLD/"configs/execution_lock.json")
    roster=OLD/"manifests/requests.json"
    assert frozen["manifests/requests.json"]==lock["roster_sha256"]==sha(roster)
    formal=read(roster)
    selected=[r for r in formal if r["condition"]["formation_energy_per_atom"]==-1.]
    groups=sorted({r["batch_id"] for r in selected})
    assert len(selected)==300 and len(groups)==15 and all(sum(r["batch_id"]==g for r in selected)==20 for g in groups)
    for selection in selected:
        assert selection["rng"]==formal[selection["candidate_id"]]["rng"]
    dump(OUT/"manifests/request_tape.json",selected)
    assets={}
    for a in ARMS:
        for step in (0,250,500,1000,2000):
            p=checkpoint(a,step)
            key=str(p.relative_to(OLD))
            assert p.is_file() and p.stat().st_size>0 and key in frozen
            assets[key]=dict(sha256=frozen[key],bytes=p.stat().st_size)
    dump(OUT/"manifests/checkpoints.json",assets)
    dump(OUT/"configs/execution_lock.json",dict(requests_per_case=300,roster_sha256=sha(OUT/"manifests/request_tape.json"),
         predecessor_roster_sha256=frozen["manifests/requests.json"],params=lock["parameters"],seed=45042,
         cards=CARDS,total_gpu_s=7200,benchmark_wall_max_s=180,extra_gate_pp=3.0,bootstrap_reps=2000,
         bootstrap_seed=read(OLD/"configs/design.json")["bootstrap_seed"]))
    print("LOCKED",len(selected),groups,len(assets))


if __name__=="__main__":
    prepare()
