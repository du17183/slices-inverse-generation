"""Seal D20000 inputs and disjoint raw request manifests."""
import shutil
from core86 import *
import core82
from data45 import START,START_SHA,STOI
from panels82 import occupied_seed_values

P81=core82.P81
P83=EXP/"P83_k2_equal_budget_independent_validation"
P85=EXP/"P85_transformer_architecture_benchmark"
P79=core82.P79

def make_roster(key,n,occupied):
    groups=sorted(read(P79/"manifests/validation_rows.json"),key=lambda r:uid(key,"condition",r["group"]))
    rows=[]
    for b in range(n//20):
        r=uid(key,"batch",b,0)%2**32
        i=0
        while r in occupied:
            i+=1
            r=uid(key,"batch",b,i)%2**32
        occupied.add(r)
        for j in range(20):
            q=groups[b*4+j//5]
            k=b*20+j
            rows.append(dict(candidate_id=k,request_id=f"P86-{key}-{k:04d}",batch_id=b,rng=r,
                target_system=q["system"],crystal_group=f"P86-{key}-{b:02d}",validation_prompt_source=q["group"],
                condition={"formation_energy_per_atom":-1.}))
    return rows

def run():
    if (OUT/"manifests/input_identity.json").exists():
        return
    assert sha(START)==START_SHA and len(STOI)==183
    ident={f.removeprefix("./"):h for h,f in (l.split("  ",1) for l in (P82/"SHA256SUMS").read_text().splitlines())}
    known=("P81_supervised_data_manifest.csv","P81_nested_splits.json","common_reference.json","composition_ridge_identity.json")
    for name in known:
        source=P82/"manifests"/name
        assert sha(source)==ident[f"manifests/{name}"]==sha(P81/"manifests"/name)
        shutil.copyfile(source,OUT/"manifests"/name)
    old_lock=read(P82/"manifests/D20000_seed821_training_lock.json")
    assert old_lock["rows_sha256"]==sha(P81/"manifests/D20000_rows.json")
    val=P79/"manifests/validation_rows.json"
    for name in ("reports/P82_protocol.md","src/train82.py","reports/P82_final_decision.md"):
        assert sha(P82/name)==ident[name]
    core82.OUT=OUT
    core82.balance(20000,SEED)
    core82.tape(20000,SEED)
    used=set(occupied_seed_values())
    for path in [*((P82/"manifests").glob("*requests.json")),*((P83/"manifests").glob("*requests.json")),*((P85/"manifests").glob("*source_requests.json"))]:
        used.update(q["rng"] for q in read(path))
    for card in (0,6):
        used.add(read(P82/"manifests"/f"benchmark_{card}.json")["benchmark_rng"])
    original=len(used)
    dev=make_roster("dev",200,used)
    test=make_roster("test",200,used)
    bench=make_roster("benchmark",20,used)
    for key,q in (("dev",dev),("test",test),("benchmark",bench)):
        dump(OUT/"manifests"/f"{key}_source_requests.json",q)
    tape=OUT/"manifests"/f"D20000_seed{SEED}_tape.npy"
    model=EXP.parent/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py"
    record=dict(start_checkpoint=str(START),start_sha256=START_SHA,model_sha256=sha(model),D20000_sha256=old_lock["rows_sha256"],validation_path=str(val),
                validation_sha256=sha(val),vocab=STOI,eligible_historical_rngs=original,train_seed=SEED,
                train_tape_sha256=sha(tape),request_sources={k:sha(OUT/"manifests"/f"{k}_source_requests.json") for k in ("dev","test","benchmark")})
    dump(OUT/"manifests/input_identity.json",record)
    print("PASS inputs; new batch RNG identities disjoint",original,len(used)-original,flush=True)
if __name__=="__main__":
    run()
