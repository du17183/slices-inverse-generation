from pathlib import Path
import csv,json
from io28 import digest,read,rows,csv_out,dump,STOI,VOCAB,BOS,EOS,WINDOW

HERE=Path(__file__).resolve().parents[1]
EXP=HERE.parent
ROOT=EXP.parent
P20=EXP/"P20_multiview_contrastive_cpu"
P26=EXP/"P26_dataset_reconstruction"
P27=EXP/"P27_pretrain_transfer"
P28=EXP/"P28_fudge_mbr"
DATA=HERE/"data"
PLAN=read(HERE/"config/pilot.json")
MODES=("C0","C2")
SEED=PLAN["pilot_seed"]
TARGET=PLAN["target"]
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
