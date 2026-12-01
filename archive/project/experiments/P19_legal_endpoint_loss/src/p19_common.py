"""P19 paths and train/validation-only source contracts."""
from pathlib import Path
import csv
import gzip
import hashlib
import json

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
P18=ROOT/"experiments/P18_graph_attention_cpu"
M1=ROOT/"experiments/P17_cross_attention/runs/joint/42/M1"
UPSTREAM=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"
PLAN=json.loads((HERE/"configs/design.json").read_text())
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
WINDOW=415
FIELDS=("formation_energy_per_atom","band_gap")


def read(path):
    return json.loads(Path(path).read_text())


def dump(relative,obj):
    p=HERE/relative
    temp=p.with_suffix(p.suffix+".partial")
    with temp.open("x") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    temp.rename(p)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def load_split():
    mapping={}
    with (ROOT/"data/metadata/structure_groups.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] in ("train","val"):
                mapping[row["split"],int(row["row"])]=row
    records={}
    for stage,n in (("train",1903),("val",238)):
        with (ROOT/f"data/splits/{stage}.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==n
        for index,row in enumerate(rows):
            h=mapping[stage,index]
            assert h["group_id"] not in records
            records[h["group_id"]]=dict(split=stage,row=index,words=row["SLICES"].strip().split(" "),
                 condition=[float(row[k]) for k in FIELDS],crystal_system=row["crystal_system"])
    assert len({tuple(r["words"]) for r in records.values()})==2141
    return records


def codebook():
    words=read(ROOT/"experiments/baseline_joint_seed42/vocab.json")["stoi"]
    assert len(words)==183 and len(set(words.values()))==183
    return words


def prior_prefixes():
    for d in sorted((P18/"data/shards").iterdir()):
        with gzip.open(d/"prefix_labels.jsonl.gz","rt") as s:
            for line in s:
                yield json.loads(line)
