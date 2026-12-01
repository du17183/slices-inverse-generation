"""Frozen inputs and small receipt helpers."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import os

from prefix_parser import Grammar

ROOT=Path(os.environ["ROOT"])
BANK=Path(os.environ["BANK"])
P1=Path(os.environ["P1"])
P2=Path(os.environ["P2"])
UPSTREAM=Path(os.environ["UPSTREAM"])
VFILE=UPSTREAM/"MatterGPT/1_train_generate/model/eform_bandgap_vocab.json"
VOCAB=json.loads(VFILE.read_text())["stoi"]
GRAMMAR=Grammar(VOCAB)
SPLIT=UPSTREAM/"MatterGPT/0_dataset"


def digest(text):
    return sha256(text.encode()).hexdigest()


def get_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,dict.fromkeys(k for r in rows for k in r))
        w.writeheader();w.writerows(rows)


def write_json(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def corpus():
    rows={fold:get_csv(SPLIT/f"{fold}_data.csv") for fold in ("train","val")}
    refs=[json.loads(line) for line in (P1/"pgcd/results/prefix_rows.jsonl").read_text().splitlines()]
    output=[]
    for row in refs:
        text=rows[row["split"]][row["source_line"]-2]["SLICES"].strip()
        assert row["strict"] and row["n_tokens"]==len(text.split()) and not row["vocab_miss"]
        assert row["replay_failures"]=={}
        output.append((f'{row["split"]}:{row["source_line"]}',text,row))
    assert len(output)==2383
    return output
