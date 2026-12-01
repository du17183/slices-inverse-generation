"""Immutable inputs and paths for the two P30 experiments."""
from pathlib import Path
from io28 import digest, read, rows, jsonl, csv_out, dump, STOI, VOCAB, BOS, EOS, WINDOW

HERE = Path(__file__).resolve().parents[1]
EXP = HERE.parent
ROOT = EXP.parent
A = EXP / "P30_constrained_decoding"
B = HERE / "curriculum"
D = read(HERE / "config/design.json")
P14 = ROOT
P16 = EXP / "P16_constraint_validation"
P17 = EXP / "P17_cross_attention"
P22 = EXP / "P22_rbf_eos_curriculum"
P26 = EXP / "P26_dataset_reconstruction"
P27 = EXP / "P27_pretrain_transfer"
P28 = EXP / "P28_fudge_mbr"
P29 = EXP / "P29_serialization_cfg"
MODES = ("C0","C2")
TASKS = ("eform","bandgap","joint")
SEEDS = tuple(D["seeds"])
ARMS = tuple(D["A_arms"])
SYSTEMS = ("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
