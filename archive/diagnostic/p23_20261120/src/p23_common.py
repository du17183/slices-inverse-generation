"""Pinned P2.3 paths, inputs and source identities."""
from pathlib import Path
from functools import lru_cache

from p21_common import PARENT, manifest, read, rows, sha, jdump, save, store

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/p23"
P22=PARENT/"p22_20261120"
P21=PARENT/"p21_20261120"
P20=PARENT/"p20_20261120"
FORMAL=P22/"results/p22"


@lru_cache
def _checks(folder):
    return {name.removeprefix("./"):digest for digest,name in
            (row.split(maxsplit=1) for row in (folder/"FILES_SHA256SUMS").read_text().splitlines())}


def verified(folder,relative):
    result=folder/relative
    if sha(result)!=_checks(folder)[relative]:
        raise ValueError(f"frozen SHA mismatch: {result}")
    return result
