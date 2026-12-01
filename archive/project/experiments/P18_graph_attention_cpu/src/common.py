"""Read only the frozen training and validation SLICES and their group IDs."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
P14=HERE.parent.parent
LIMIT=415


@dataclass(frozen=True)
class Example:
    split: str
    row: int
    group: str
    words: tuple[str,...]


def load():
    entries=[]
    groups={}
    with (P14/"data/metadata/structure_groups.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] in {"train","val"}:
                groups[row["split"],int(row["row"])]=row["group_id"]
    for split,size in (("train",1903),("val",238)):
        with (P14/f"data/splits/{split}.csv").open() as stream:
            source=list(csv.DictReader(stream))
        assert len(source)==size
        for j,x in enumerate(source):
            words=tuple(x["SLICES"].strip().split(" "))
            assert all(words) and len(words)<=LIMIT
            entries.append(Example(split,j,groups[split,j],words))
    assert len({e.group for e in entries})==len(entries)==2141
    assert len({e.words for e in entries})==len(entries)
    return entries


def vocab():
    original=P14/"experiments/baseline_joint_seed42/vocab.json"
    reference=json.loads(original.read_text())["stoi"]
    assert len(reference)==183 and sorted(reference.values())==list(range(183))
    for t in ("eform","bandgap","joint"):
        for seed in (42,43,44):
            f=P14/f"experiments/baseline_{t}_seed{seed}/vocab.json"
            assert json.loads(f.read_text())["stoi"]==reference
    return reference


def dump(path,value):
    p=HERE/path
    with p.open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
