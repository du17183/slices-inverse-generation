"""Use P82's byte-identical P81 common reference and current seed-specific exposures."""
import argparse
import time

import numpy as np
import stats81 as old

from core82 import P81,read,dump,rows,tape,sha
import core82
from core85 import OUT,BOOT,BOOT_SEED,PHASES
from core85 import manifest,roster
from structure82 import augmented


def dataset(n):
    return (rows(n),*tape(n,0))

def match(case):
    t=time.monotonic()
    conf=old.CASES[case]
    n,step=conf["n"],conf["step"]
    group_counts=dict.fromkeys(old.TRAIN_IDS[20000],0)
    if n:
        order,_=tape(n,conf["training_seed"])
        counts=np.bincount(order[:step].ravel(),minlength=n)
        group_counts.update({r["group"]:int(c) for r,c in zip(rows(n),counts,strict=True)})
    old.analyze77.FREQUENCY[step]=group_counts
    root=old.PHASE_ROOT
    augmented(case,step,root)
    dest=root/"analysis"/f"rows_{case}.json"
    records=read(dest)
    matcher=old.analyze77.matcher()
    for i,r in enumerate(records):
        old.discover_common(r,read(root/"reconstruction/results"/case/f"{i:04}.json"),matcher)
        r["Ridge"]=float(old.COEFF.predict(old.match79.features(r["formula"])[None,old.FEATURES])[0]) if r["reasonable"] else None
    dump(dest,records)
    dump(root/"analysis"/f"work_{case}.json",dict(match_s=time.monotonic()-t))


def run(phase):
    core82.OUT=OUT
    for name in ("common_reference.json","composition_ridge_identity.json"):
        assert sha(OUT/"manifests"/name)==sha(P81/"manifests"/name)
    old.OUT=OUT
    old.BOOT=BOOT
    old.BOOT_SEED=BOOT_SEED
    old.manifest=lambda phase:{k:dict(v,arm=v['method']) for k,v in manifest(phase).items()}
    old.roster=roster
    old.data=dataset
    old.sizes=lambda:(1847,20000)
    old.match=match
    old.run(phase)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=PHASES)
    run(p.parse_args().phase)
