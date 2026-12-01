from pathlib import Path
import hashlib
import csv
import json

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
EXP=ROOT/"experiments"
P27=EXP/"P27_pretrain_transfer"
P26=EXP/"P26_dataset_reconstruction"
P17=EXP/"P17_cross_attention"
PLAN=json.loads((HERE/"config/pilot.json").read_text())
SPLIT=json.loads((ROOT/"data/splits/split_manifest_v2.json").read_text())
VOCAB=tuple(SPLIT["vocab"])
STOI={t:i for i,t in enumerate(VOCAB)}
WINDOW=SPLIT["block_size"]
BOS,EOS=STOI[">"],STOI["<"]
ARMS=("T0","T1","T2","T3","T0equal")
MODES=("C0","C2")
CENTER=PLAN["window_center"]
HALF=PLAN["window_half"]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for slab in iter(lambda:f.read(1024*1024),b""):
            h.update(slab)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path,obj):
    path=Path(path)
    temp=path.with_name(path.name+".partial")
    with temp.open("x") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    temp.rename(path)


def csv_out(path,data,fields=None):
    path=Path(path)
    temp=path.with_name(path.name+".partial")
    if fields is None:
        fields=list(dict.fromkeys(k for r in data for k in r))
    with temp.open("x",newline="") as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader()
        out.writerows(data)
    temp.rename(path)
