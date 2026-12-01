from pathlib import Path
import csv
import hashlib
import json

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
P26=HERE.parent/"P26_dataset_reconstruction"
P17=HERE.parent/"P17_cross_attention"
UP=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
DATA=HERE/"data_manifest"
PLAN=json.loads((HERE/"config/pilot.json").read_text())
SPLIT=json.loads((ROOT/"data/splits/split_manifest_v2.json").read_text())
VOCAB=tuple(SPLIT["vocab"])
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
STOI={s:i for i,s in enumerate(VOCAB)}
BOS,EOS=STOI[">"],STOI["<"]
WINDOW=415


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_hash(f)


def stream_hash(f):
    h=hashlib.sha256()
    for part in iter(lambda:f.read(1024*1024),b""):
        h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, data):
    path=Path(path)
    part=path.with_name(path.name+".partial")
    with part.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    part.rename(path)


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def tab(path,records):
    path=Path(path)
    part=path.with_name(path.name+".partial")
    with part.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    part.rename(path)
