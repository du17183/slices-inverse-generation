"""P8 paths and frozen sources; P7 imports are only called as observers."""
from pathlib import Path
import hashlib
import os
import csv
import json

import numpy as np

from p7_common import (ROOT as P7,P6,P0,UPSTREAM,Stage2,filehash,jsonl,read_json,write_json,
                       serial,datahash,delta_metrics,projected_gradient,segment_crosses_quadratic)

P8=Path(os.environ["P8_ROOT"])
SPEC=read_json(P8/"configs/protocol.json")


def csvout(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def seed_for(label):
    return int.from_bytes(hashlib.sha256(f"{SPEC['seed']}:{label}".encode()).digest()[:8],"little")


def sources():
    return {r["id"]:r for r in jsonl(P0/"amfr/profiling/cohort.jsonl")}


def context_file(name):
    files={
      "cal":P7/"calibration/calibration_contexts.jsonl.gz","val":P7/"calibration/validation_contexts.jsonl.gz",
      "p6_48":P7/"paired_48/paired_48_contexts.jsonl.gz","p7_40":P7/"independent_hard_cases/independent_hard_contexts.jsonl.gz",
      "new_40":P8/"independent_hard_cases/new_contexts.jsonl.gz"}
    return files[name]

