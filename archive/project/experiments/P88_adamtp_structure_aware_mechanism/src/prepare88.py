"""Freeze the new tape, role manifest, quotas, and non-overlapping request streams."""
from pathlib import Path
from shutil import copyfile
import numpy as np

from common88 import *
from data45 import START, START_SHA, STOI
import core82
from panels82 import occupied_seed_values
from events88 import build

def requests(phase,n,occupied):
    source=Path(read(P86/"manifests/input_identity.json")["validation_path"])
    groups=sorted(read(source),key=lambda r:uid(phase,"condition",r["group"]))
    out=[]
    gap=f"P88-{SEED}-{phase}"
    for b in range(n//20):
        j=0
        while (rng:=uid(SEED,phase,"batch",b,j)%2**32) in occupied:
            j+=1
        occupied.add(rng)
        for i in range(20):
            k=b*20+i
            q=groups[4*b+i//5]
            out.append(dict(candidate_id=k,request_id=f"{gap}-{k:04d}",batch_id=b,rng=rng,target_system=q["system"],
                            crystal_group=f"{gap}-{b:03d}",validation_prompt_source=q["group"],
                            condition={"formation_energy_per_atom":CFG["condition"]}))
    assert len(out)==n
    return out

def run():
    m=ROOT/"manifests"
    verify(m/"protocol.sha256")
    prior=read(P86/"manifests/input_identity.json")
    v87=read(PREV/"configs/protocol.json")
    seen={prior["train_seed"],*v87["seeds"]}
    assert SEED not in seen
    assert sha(START)==START_SHA==prior["start_sha256"] and len(STOI)==183 and prior["vocab"]==STOI
    assert sha(core82.P81/"manifests/D20000_rows.json")==prior["D20000_sha256"]
    assert sha(Path(prior["validation_path"]))==prior["validation_sha256"]
    core82.OUT=ROOT
    core82.balance(20000,SEED)
    tape,lock=core82.tape(20000,SEED)
    assert tape.shape==(2000,32)
    for name in ("P81_supervised_data_manifest.csv","P81_nested_splits.json","common_reference.json","composition_ridge_identity.json","adam_depths.npy","adam_entropy.json"):
        copyfile(P86/"manifests"/name,m/name)
    assert sha(m/"adam_depths.npy")==read(m/"adam_entropy.json")["depth_sha256"]
    dump(m/"input_identity.json",prior|dict(train_seed=SEED,tape_sha256=lock["tape_sha256"]))
    dump(ROOT/"configs/compute_lock.json",dict(arms=ARMS,max_updates=2000,warm=WARM,optimization_seed=SEED,batch=32,
         train_cards=CARDS,tape_sha256=lock["tape_sha256"],protocol_sha256=sha(ROOT/"configs/protocol.json")))
    occupied=set(occupied_seed_values())
    for rd in (core86.P82,ROOT.parent/"P83_k2_equal_budget_independent_validation",ROOT.parent/"P85_transformer_architecture_benchmark",P86,
               *(PREV/"runs"/str(s) for s in v87["seeds"])):
        for f in (rd/"manifests").glob("*requests.json"):
            occupied.update(q["rng"] for q in read(f))
    nold=len(occupied)
    for phase,n in (("dev",CFG["dev_n"]),("test",CFG["formal_n"])):
        dump(m/f"{phase}_source_requests.json",requests(phase,n,occupied))
    dump(m/"seed_identity.json",dict(train_seed=SEED,previous_training_seeds=sorted(seen),prior_request_streams=nold,new_batch_rngs=len(occupied)-nold))
    build(core82.rows(20000))
    keep=[*m.glob("D20000*"),*m.glob("P88_*event*"),*m.glob("P88_*role*"),m/"P88_fixed_coverage_quotas.json",
          m/"input_identity.json",m/"seed_identity.json",m/"adam_depths.npy",m/"adam_entropy.json",
          m/"dev_source_requests.json",m/"test_source_requests.json",ROOT/"configs/compute_lock.json",
          m/"common_reference.json",m/"composition_ridge_identity.json"]
    freeze(m/"data_freeze.sha256",set(keep))
    print("P88 DATA SEALED",read(m/"P88_event_audit.json")["parsed"],"of 20000. New batch RNGs:",len(occupied)-nold,flush=True)

if __name__=="__main__":
    run()
