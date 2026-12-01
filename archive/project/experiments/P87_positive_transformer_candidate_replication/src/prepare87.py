"""Verify inputs, reproduce independent data tapes, and freeze request identities."""
import hashlib
import time
from shutil import copyfile
from common87 import *
import core82
from data45 import START,START_SHA,STOI
from panels82 import occupied_seed_values

P82=core86.P82
P81=core82.P81

def uid(*fields):
    return int.from_bytes(hashlib.sha256(("P87-20261128-v1:"+":".join(map(str,fields))).encode()).digest()[:8],"big")

def roster(seed,phase,n,occupied):
    source=Path(read(OLD/"manifests/input_identity.json")["validation_path"])
    groups=sorted(read(source),key=lambda r:uid(seed,phase,"condition",r["group"]))
    ans=[]
    assert n%20==0 and len(groups)>=n//5
    for b in range(n//20):
        j=0
        while (r:=uid(seed,phase,"batch",b,j)%2**32) in occupied:
            j+=1
        occupied.add(r)
        for i in range(20):
            k=b*20+i
            q=groups[4*b+i//5]
            gap=f"P87-{seed}-{phase}"
            ans.append(dict(candidate_id=k,request_id=f"{gap}-{k:04d}",batch_id=b,rng=r,
                target_system=q["system"],crystal_group=f"{gap}-{b:03d}",validation_prompt_source=q["group"],
                condition={"formation_energy_per_atom":LOCK["conditional_target"]}))
    return ans

def run():
    assert not (ROOT/"manifests/input_freeze.sha256").exists()
    expected={path:h for h,path in (s.split("  ",1) for s in (OLD/"SHA256SUMS").read_text().splitlines())}
    required=("src/core86.py","src/train86.py","src/architecture86.py","src/modules86.py","src/generate86.py","src/cpu86.py",
              "src/panels86.py","src/stats86.py","src/entropy86.py","src/probability86.py","src/accuracy86.py","src/validation86.py",
              "manifests/input_identity.json","manifests/adam_depths.npy","manifests/adam_entropy.json","reports/P86_final_decision.md")
    for f in required:
        assert sha(OLD/f)==expected[f],f
    meta=read(OLD/"manifests/input_identity.json")
    assert sha(START)==START_SHA and len(STOI)==183 and meta["vocab"]==STOI
    assert sha(P81/"manifests/D20000_rows.json")==meta["D20000_sha256"]
    assert sha(Path(meta["validation_path"]))==meta["validation_sha256"]
    prior_seed=meta["train_seed"]
    assert prior_seed not in RUNS and set(RUNS).isdisjoint(str(p.name).split("_")[1].removeprefix("seed")
              for p in (OLD/"manifests").glob("D20000_seed*_training_lock.json"))
    begin=time.monotonic()
    cal=read(OLD/"manifests/adam_entropy.json")
    assert cal["depth_sha256"]==sha(OLD/"manifests/adam_depths.npy")
    assert cal["input_D20000"]==meta["D20000_sha256"] and cal["frozen_sha"]==START_SHA
    audit=dict(historical=cal,reference_held_s=LOCK["calibration"]["reference_hold_s"],
        calibration_code_sha=expected["src/entropy86.py"],historical_cpu_gpu_split="CPU work was not separately timed",
        historical_loop_and_assign_wall_s=cal["wall_s"],verified_cpu_wall_s=time.monotonic()-begin,
        input_rows=20000,test_data_used=False,seed_dependent=False,new_GPU_calibration_s=0)
    dump(ROOT/"manifests/calibration_receipt.json",audit)
    occupied=set(occupied_seed_values())
    for d in (P82,ROOT.parent/"P83_k2_equal_budget_independent_validation",ROOT.parent/"P85_transformer_architecture_benchmark",OLD):
        for f in (d/"manifests").glob("*requests.json"):
            occupied.update(q["rng"] for q in read(f))
    historical=len(occupied)
    lane_map={}
    stamps=[]
    for seed in RUNS:
        d=directory(seed)
        for k in ("manifests","configs","logs","training","runtime"):
            (d/k).mkdir(parents=True,exist_ok=True)
        core82.OUT=d
        core82.balance(20000,seed)
        tape,ref=core82.tape(20000,seed)
        assert ref["rows_sha256"]==meta["D20000_sha256"] and tape.shape==(2000,32)
        conf=dict(AUTH,train_seed=seed,training_cards={m:(0 if (seed+idx)%2 else 6) for idx,m in enumerate(METHODS)})
        dump(d/"configs/devices.json",conf)
        lane_map[seed]=conf["training_cards"]
        dump(d/"configs/compute_lock.json",dict(arms=METHODS,max_updates=2000,clock_s=60))
        for fn in ("P81_supervised_data_manifest.csv","P81_nested_splits.json","common_reference.json","composition_ridge_identity.json","adam_depths.npy","adam_entropy.json"):
            copyfile(OLD/"manifests"/fn,d/"manifests"/fn)
        dump(d/"manifests/input_identity.json",meta|dict(train_seed=seed,train_tape_sha256=ref["tape_sha256"]))
        for phase,n in (("dev",LOCK["dev_n"]),("test",LOCK["formal_n"])):
            dump(d/"manifests"/f"{phase}_source_requests.json",roster(seed,phase,n,occupied))
        for item in (d/"configs").glob("*.json"):
            stamps.append(item)
        stamps.extend((d/"manifests").iterdir())
        jobs=d/"configs/train_runs"
        jobs.mkdir()
        for m,card in conf["training_cards"].items():
            f=jobs/f"{m}.json"
            dump(f,dict(arm=m,seed=seed,card=card,tape_sha256=ref["tape_sha256"],model_sha256=START_SHA,
                        protocol_sha256=sha(ROOT/"configs/protocol.json"),
                        source_trainer_sha=expected["src/train86.py"],adapted_trainer_sha=sha(ROOT/"src/train87_impl.py")))
            stamps.append(f)
    dump(ROOT/"manifests/queue.json",lane_map)
    dump(ROOT/"manifests/source_identity.json",dict(frozen_paths={f:expected[f] for f in required},
         seeds=RUNS,P86_seed=prior_seed,preexisting_sampling_seeds=historical,
         new_sampling_seed_count=len(occupied)-historical))
    stamps.extend(ROOT/"manifests"/f for f in ("calibration_receipt.json","queue.json","source_identity.json"))
    stamps.extend(ROOT/"src"/f for f in ("train87_impl.py","lease87.py","worker87.py","prepare87.py","train_queue87.sh","env87.sh","common87.py"))
    (ROOT/"manifests/input_freeze.sha256").write_text("".join(f"{sha(f)}  {f.relative_to(ROOT)}\n" for f in sorted(stamps)))
    print("P87 input identity PASS",RUNS,"new batch RNGs",len(occupied)-historical,flush=True)

if __name__=="__main__":
    run()
