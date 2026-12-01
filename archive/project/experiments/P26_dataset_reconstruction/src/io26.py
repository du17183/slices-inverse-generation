"""P26 artifact helpers and immutable input identities."""
from pathlib import Path
import csv
import hashlib
import json

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
FIELDS=("formation_energy_per_atom","band_gap")
SPLITS=("train","val","test")
V4=ROOT/"repositories/SLICES-v4.0.2"
MP=ROOT/"repositories/SLICES/data/mp20"
MINI=V4/"MatterGPT/raw_mp20_dataset_mini.csv"
FROZEN=ROOT/"data"
CONTRACT=json.loads((HERE/"data/admission_contract.json").read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as file:
        for part in iter(lambda:file.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def rows(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def load(path):
    return json.loads(Path(path).read_text())


def json_out(name,value):
    path=HERE/name
    with path.with_suffix(".partial").open("x") as file:
        json.dump(value,file,ensure_ascii=False,indent=2,allow_nan=False)
        file.write("\n")
    path.with_suffix(".partial").rename(path)


def csv_out(name,values,fields=None):
    path=HERE/name
    if fields is None:
        fields=list(dict.fromkeys(k for row in values for k in row))
    part=path.with_suffix(".partial")
    with part.open("x",newline="") as f:
        tab=csv.DictWriter(f,fieldnames=fields)
        tab.writeheader()
        tab.writerows(values)
    part.rename(path)
