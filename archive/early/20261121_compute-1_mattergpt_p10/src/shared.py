import csv
import hashlib
import json
from pathlib import Path


OUT=Path(__file__).resolve().parents[1]
DXL=OUT.parents[1]
BASE=DXL/"slices_baseline_diagnostic_20261120"
P9=OUT.parent/"20261121_compute-1_mattergpt_p9"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def literal_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def json_rows(path):
    with Path(path).open() as file:
        return [json.loads(line) for line in file if line.strip()]


def csv_rows(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def row_index(rows, key):
    out={}
    for row in rows:
        k=row[key]
        if k in out:
            raise ValueError(f"duplicate {key}: {k}")
        out[k]=row
    return out


def csv_output(path,rows,fields=()):
    rows=list(rows)
    if not fields:
        fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
