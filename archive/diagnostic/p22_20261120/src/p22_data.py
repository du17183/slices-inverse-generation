"""Identity-locked reuse of the P2.1 endpoints and frozen inputs."""
from functools import lru_cache
from pathlib import Path
from collections import Counter

import numpy as np
from pymatgen.core import Structure
import recover as p21_recover
from p21_common import PARENT, manifest, read, rows, sha, aligned_graph, structure, jdump, save, store

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/p22"
PRIOR=PARENT/"p21_20261120"
P21=PRIOR/"results/p21"


@lru_cache
def old_files():
    return {name.removeprefix("./"):digest for digest,name in
            (line.split(maxsplit=1) for line in (PRIOR/"FILES_SHA256SUMS").read_text().splitlines())}


def locked(name):
    path=PRIOR/name
    assert sha(path)==old_files()[name],name
    return path


@lru_cache
def recs():
    arms=read(locked("results/p21/pilot_results.json"))+read(locked("results/p21/expansion_results.json"))
    return {(r["candidate_id"],r["arm"]):r for r in arms}


def geometry(cid,arm):
    if arm=="original":
        return structure(manifest()[cid+"-original"])
    if arm=="R0":
        return structure(manifest()[cid+"-S0"])
    if arm=="R1":
        return structure(manifest()[cid+"-S1"])
    rec=recs()[cid,arm]
    return Structure.from_dict(read(locked("results/p21/"+rec["structure_path"])))


def cohort():
    ids=sorted({cid for cid,_ in recs()})
    focused=[cid for cid in ids if recs()[cid,"R3"]["subset"]=="generated" and
             recs()[cid,"R3"]["edge_satisfied"]>=.95 and recs()[cid,"R3"]["relation"].startswith("DIFFERENT")]
    prior_conflicts=[cid for cid in ids if recs()[cid,"R3"]["subset"]=="generated" and
                     recs()[cid,"R3"]["interval_conflicts"]]
    controls=[cid for cid in ids if recs()[cid,"R0"]["subset"]=="control"]
    assert (len(ids),len(focused),len(prior_conflicts),len(controls))==(106,10,22,20)
    return ids,focused,prior_conflicts,controls


def calibration():
    p21_recover.COMMON=p21_recover.calibrate()


def arm_data(cid):
    return p21_recover.new_arm_data(manifest()[cid+"-S0"])
