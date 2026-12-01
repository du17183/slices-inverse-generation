import csv
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]
DXL=OUT.parents[1]
P9=OUT.parent/"20261121_compute-1_mattergpt_p9"
P10=OUT.parent/"20261121_compute-1_mattergpt_p10"
BASE=DXL/"slices_baseline_diagnostic_20261120"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(value).hexdigest()

def js(path):
    return Path(path).read_text()

def json_data(path):
    return json.loads(js(path))

def load_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")

def write_csv(path,rows,fieldnames=None):
    rows=list(rows)
    fields=fieldnames or list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def yes(value):
    return value in (True,"True","true",1,"1")
