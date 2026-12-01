"""Pinned P31 paths and the exact semantics of held-out conditions."""
from pathlib import Path
import hashlib
import json

from io28 import digest,read,rows,jsonl,csv_out,dump,STOI,VOCAB,BOS,EOS,WINDOW
from readout28 import decode_completion

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent.parent
EXP=HERE.parent
A30=EXP/"P30_constrained_decoding"
B30=EXP/"P30_constrained_curriculum"
P16=EXP/"P16_constraint_validation"
P17=EXP/"P17_cross_attention"
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P28=EXP/"P28_fudge_mbr"
P29=EXP/"P29_serialization_cfg"
DATA=HERE/"data"
D=read(HERE/"config/design.json")
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")


def condition_key(r):
    return json.dumps([r["task"],r["condition"],r["target_system"]],
                      ensure_ascii=False,sort_keys=True,separators=(",",":"))


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([D["seed"],*parts],sort_keys=True).encode()).digest()[:8],"big")


def endpoint(rec):
    return Path(rec["evidence_dir"])/rec["structure_json"]


def archive_member(archive,path,manifest="SHA256SUMS"):
    expected=path.relative_to(archive)
    with (archive/manifest).open() as source:
        hits=[line.split("  ",1)[0] for line in source
              if Path(line.rstrip("\n").split("  ",1)[-1])==expected]
    sh=digest(path)
    if len(hits)!=1 or hits[0]!=sh:
        raise ValueError(f"Invalid frozen identity: {path}")
    return sh
