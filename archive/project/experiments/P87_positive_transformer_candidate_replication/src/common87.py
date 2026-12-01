"""One independent filesystem root and tape per training seed."""
from pathlib import Path
import os
import core86
from core86 import dump,read,sha

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/"P86_large_scale_transformer_innovation_search"
RUNS=(8701,8702,8703)
METHODS=("MLE","K2","AdaMTP","SATFormer","MegaEMA","MTPCurriculumReverse")
LOCK=read(ROOT/"configs/protocol.json")
AUTH=LOCK["authorization"]

def directory(seed):
    assert seed in RUNS
    return ROOT/"runs"/str(seed)

def activate(seed):
    out=directory(seed)
    core86.SEED=seed
    core86.OUT=out
    core86.METHODS=METHODS
    core86.AUTH=read(out/"configs/devices.json")
    core86.BOOT_SEED=seed+870017
    core86.manifest.cache_clear()
    core86.roster.cache_clear()
    return out
