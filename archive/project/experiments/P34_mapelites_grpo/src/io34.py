from pathlib import Path
import hashlib
import numpy as np
from io28 import VOCAB,STOI,BOS,EOS,WINDOW,digest,read,rows,dump,csv_out
from readout28 import decode_completion
HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
ROOT=EXP.parent
DATA=HERE/"data"
PLAN=read(HERE/"config/design.json")
A=PLAN["map"]
B=PLAN["grpo"]
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P31=EXP/"P31_dpp_dpo"
P32=EXP/"P32_mrt_graph_dbs"
from io33 import check_frozen

def rngseed(*parts):
    return int.from_bytes(hashlib.sha256(repr((PLAN["seed"],*parts)).encode()).digest()[:4],"big")%2**30

def rng(*parts):
    return np.random.default_rng(rngseed(*parts))

def db():
    f=P26/"reports/P26_dataset_A_manifest.csv"
    return rows(f)
