"""P32 archive identities; no legacy write routes."""
from pathlib import Path
import hashlib
import json
from io28 import digest,read,rows,jsonl,csv_out,dump,STOI,VOCAB,BOS,EOS,WINDOW
from readout28 import decode_completion

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
ROOT=EXP.parent
P17=EXP/"P17_cross_attention"
P18=EXP/"P18_graph_attention_cpu"
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P28=EXP/"P28_fudge_mbr"
P30=EXP/"P30_constrained_curriculum"
P31=EXP/"P31_dpp_dpo"
DATA=HERE/"data"
D=read(HERE/"config/design.json")
G=D["graph"]
M=D["mrt"]
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")

def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([D["seed"],*parts],sort_keys=True).encode()).digest()[:8],"big")

def member(archive,file):
    target=file.relative_to(archive)
    with (archive/"SHA256SUMS").open() as f:
        expected=[r.split("  ",1)[0] for r in f
                    if Path(r.rstrip("\n").split("  ",1)[-1])==target]
    sh=digest(file)
    if len(expected)!=1 or sh!=expected[0]:
        raise ValueError(f"Frozen archive member differs: {file}")
    return sh
