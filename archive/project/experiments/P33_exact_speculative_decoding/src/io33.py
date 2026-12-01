from pathlib import Path
import numpy as np
from io28 import VOCAB,STOI,BOS,EOS,WINDOW,digest,read,rows,dump,csv_out
from readout28 import decode_completion

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXP=ROOT/"experiments"
DATA=HERE/"data"
D=read(HERE/"config/design.json")
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")


def check_frozen(archive,path):
    path=Path(path)
    relative=str(path.relative_to(archive))
    records=(archive/"SHA256SUMS").read_text().splitlines()
    sha=[r.split("  ",1)[0] for r in records if r.split("  ",1)[-1].removeprefix("./")==relative]
    if len(sha)!=1 or digest(path)!=sha[0]:
        raise ValueError(f"Archive identity mismatch: {path}")
    return sha[0]


def normalize(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any(p<0) or p.sum()<=0:
        raise ValueError("Invalid categorical probabilities")
    return p/p.sum()
