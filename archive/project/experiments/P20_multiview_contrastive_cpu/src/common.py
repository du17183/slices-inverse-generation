"""Immutable input identity and development-only records for P20."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
DESIGN=json.loads((HERE/"configs/design.json").read_text())
VOCAB=ROOT/"experiments/baseline_joint_seed42/vocab.json"
M1=ROOT/"experiments/P17_cross_attention/runs/joint/42/M1"
PROPERTIES=("formation_energy_per_atom","band_gap")


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda:source.read(1024*1024),b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def seed(*fields):
    key=":".join(map(str,(DESIGN["rng_seed"],*fields)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],"big")


def load(path):
    return json.loads(Path(path).read_text())


def write(path,data):
    path=HERE/path
    scratch=path.with_suffix(path.suffix+".partial")
    with scratch.open("x") as output:
        json.dump(data,output,ensure_ascii=False,indent=2,allow_nan=False)
        output.write("\n")
    scratch.rename(path)


def read_lines(path):
    with (HERE/path).open() as source:
        return [json.loads(line) for line in source]


def records():
    by_split=defaultdict(list)
    with (ROOT/"data/metadata/structure_groups.csv").open() as source:
        for row in csv.DictReader(source):
            by_split[row["split"]].append(row)
    cifs=load(ROOT/"data/raw/cifs_filtered.json")
    out={}
    for split in DESIGN["valid_splits"]:
        with (ROOT/f"data/splits/{split}.csv").open() as source:
            samples=list(csv.DictReader(source))
        for item in by_split[split]:
            group=item["group_id"]
            assert group not in out
            item["source_cif_index"]=int(item["source_cif_index"])
            out[group]={**samples[int(item["row"])],**item,
                        "cif":cifs[item["source_cif_index"]]["cif"]}
    assert len(out)==2141
    return out


def cohort(groups):
    priority={}
    for split,limit in (("train",DESIGN["pilot_train_groups"]),("val",DESIGN["pilot_val_groups"])):
        ordered=sorted((k for k in groups if groups[k]["split"]==split),key=lambda k:seed("cohort",k))
        for i,group in enumerate(ordered):
            priority[group]=(int(i>=limit),split,i)
    return priority
