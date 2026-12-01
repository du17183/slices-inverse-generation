"""Independently reconcile the sealed P88 objective with P89's realized batches."""
from pathlib import Path
import json
import numpy as np

from run_panel import TOP, SEEDS, read, dump, sha
import core82

def run():
    rows=core82.rows(20000)
    lengths=np.array([len(x["ids"])-1 for x in rows])
    all_seed={}
    for seed in SEEDS["P89"]:
        root=TOP/"runs"/str(seed)
        m=root/"manifests"
        core82.OUT=root
        tape,desc=core82.tape(20000,seed)
        packed={}
        for arm in ("AdaMTP","TypeMatchedRandom","FixedCoverage","MLE","K2"):
            r=root/"training"/arm
            verdict=read(r/"done.json")
            assert verdict["total_updates"]==2000 and verdict["seed"]==seed
            assert sha(r/"mask_actual_packed.npy")==verdict["mask_sha256"] and sha(r/"updates.jsonl")==verdict["trace_sha256"]
            rows=[json.loads(line) for line in (r/"updates.jsonl").read_text().splitlines()]
            assert len(rows)==2000
            burn=verdict["warm_steps"]
            assert burn in (0,50)
            for i,x in enumerate(rows):
                iswarm=i<burn
                row=i if iswarm else i-burn
                assert x["physical_update"]==i+1 and x["tape_position"]==row
                assert x["tokens"]==lengths[tape[row]].sum()
                assert x["main_active_tokens"]==(0 if iswarm else x["tokens"])
            if arm in ("FixedCoverage","TypeMatchedRandom"):
                plan=m/f"P88_mask_plan_{arm}.npy"
                assert np.array_equal(np.load(plan,mmap_mode="r"),np.load(r/"mask_actual_packed.npy",mmap_mode="r"))
                psha=sha(plan)
            else:
                psha=None
            packed[arm]=dict(physical_steps=len(rows),warm=burn,main_tokens=sum(v["main_active_tokens"] for v in rows),
              full_span_totals=list(map(int,np.sum([v["span_counts"] for v in rows],axis=0))),
              exact_plan_sha=psha,step1500_joint_receipt=read(r/"step_1500.json"))
        ref=packed["AdaMTP"]
        for arm in ("TypeMatchedRandom","FixedCoverage"):
            assert ref["full_span_totals"]==packed[arm]["full_span_totals"]
            assert ref["main_tokens"]==packed[arm]["main_tokens"]
        all_seed[str(seed)]=dict(tape_sha=desc["tape_sha256"],arms=packed)
    f=TOP/"manifests/training_tape_and_mask_reconciliation.json"
    dump(f,dict(status="PASS",logical_batches=30000,seeds=all_seed))
    print(f)

if __name__=="__main__":
    run()
