"""Paths and identity-checked reads of the fixed P2.3 experiment."""
from pathlib import Path
from p23_common import PARENT,P20,P21,P22,FORMAL,manifest,read,rows,sha,jdump,save,store,verified

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/p24"
P23=PARENT/"p23_20261120"
P23_DATA=P23/"results/p23"
