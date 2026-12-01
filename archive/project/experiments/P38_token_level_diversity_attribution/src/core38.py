"""Frozen source references and same-prefix decoding transforms."""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np
import torch

from io30 import A, ARMS, BOS, EOS, EXP, P16, P26, ROOT, STOI, VOCAB, WINDOW, csv_out, digest, read
from infer import filtered

HERE=Path(__file__).resolve().parents[1]
DATA=HERE/"data"
RUN=HERE/"runs"
PLAN=read(P16/"configs/design.json")
BLOCKS={b["id"]:b for b in PLAN["blocks"]}
N=len(VOCAB)
T,K,P=PLAN["t"],PLAN["k"],PLAN["p"]
PRIMARY=("Node","U","V","Periodic","EOS")
COMPONENTS=("EOS_phase","node_cap","references","edge_budget","cover_budget","lexical")
INTERACTIONS=(("EOS_phase","cover_budget"),("node_cap","references"),
              ("references","edge_budget"),("lexical","cover_budget"))


def dump(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def write_lines(path, iterable):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    with gzip.open(temporary,"wt",encoding="utf-8") as f:
        for row in iterable:
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    temporary.replace(path)


def stream(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def seed_for(*words):
    message="P38-v1:"+":".join(map(str,words))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8],"big") % (2**63-1)


def probabilities(logits, mask=None, trunc=True):
    z=logits/T
    if mask is not None:
        assert bool(mask.any(-1).all())
        z=z.masked_fill(~mask,-torch.inf)
    return torch.softmax(filtered(z,K,P) if trunc else z,dim=-1)
