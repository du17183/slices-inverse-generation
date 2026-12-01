"""Read-only access to the frozen development data and model identities."""
import csv
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
DESIGN=json.loads((HERE/"configs/design.json").read_text())
KEYS={"eform":"formation_energy_per_atom","bandgap":"band_gap"}
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
WINDOW=415


def load(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as source:
        for line in source:
            yield json.loads(line)


def write(path,data):
    path=HERE/path
    p=path.with_suffix(path.suffix+".partial")
    with p.open("x") as out:
        json.dump(data,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
    p.rename(path)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda:source.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def records():
    mapping={}
    with (ROOT/"data/metadata/structure_groups.csv").open() as fd:
        for r in csv.DictReader(fd):
            if r["split"] in ("train","val"):
                mapping[r["split"],int(r["row"])]=r
    result={}
    for split,n in (("train",1903),("val",238)):
        with (ROOT/f"data/splits/{split}.csv").open() as fd:
            source=list(csv.DictReader(fd))
        for i,r in enumerate(source):
            key=mapping[split,i]["group_id"]
            assert key not in result
            result[key]=dict(group=key,split=split,words=r["SLICES"].strip().split(" "),
                eform=float(r[KEYS["eform"]]),bandgap=float(r[KEYS["bandgap"]]),
                system=r["crystal_system"])
        assert len(source)==n
    assert len(result)==2141
    return result


def endpoint_roles():
    result=defaultdict(dict)
    with gzip.open(ROOT/"experiments/P19_legal_endpoint_loss/data/full_endpoint_metadata.jsonl.gz","rt") as fd:
        for line in fd:
            row=json.loads(line)
            result[row["group"]][row["t"]]=row["role"], row["gold_id"]
    assert len(result)==2141
    return result


def baseline(task,seed):
    return ROOT/f"experiments/baseline_{task}_seed{seed}"


def model_path(task,seed):
    return ROOT/f"experiments/P17_cross_attention/runs/{task}/{seed}/M1"


def vocab():
    return load(baseline("joint",42)/"vocab.json")["stoi"]
