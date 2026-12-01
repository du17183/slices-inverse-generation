"""Immutable P78 phases and separated sampling domains."""
import json
import os
from hashlib import sha256
from pathlib import Path
from common77 import ARMS,CARDS,EXP,OLD,checkpoint,read,dump,sha

OUT=Path(__file__).resolve().parents[1]
P77=EXP/"P77_finetuning_capability_retention"
STEPS=(0,250,500,1000,2000)
CORE=("Frozen","Frozen-T","MLE","K2","BSP","BSP-Shuffled")
METHOD=dict(A1="MLE",A2="K2",A3="BSP",A4="BSP-Shuffled")


def phase(k):
    assert k in ("dev","test")
    return OUT/k


def roster(k):
    location=OUT/"manifests"/f"{k}_requests.json"
    lock=read(phase(k)/"configs/execution_lock.json")
    assert sha(location)==lock["roster_sha256"]
    rows=read(location)
    assert len(rows)==lock["requests_per_case"]
    return rows


def case(arm,step):
    return "A0s0000" if step==0 else f"{arm}s{step:04}"


def arm_manifest(k):
    return read(phase(k)/"configs/cases.json")


def asset_id(arm,step):
    return read(P77/"manifests/checkpoints.json")[f"training/{arm}/step_{step}.pt"]["sha256"]


def historical_seeds():
    pos=OLD/"manifests/requests.json"
    protocol=read(OLD/"configs/execution_lock.json")
    assert sha(pos)==protocol["roster_sha256"]
    rows=read(pos)
    bench=read(OLD/"generation/benchmark/block_000.json")["records"]
    return {r["rng"] for r in rows}|{r["rng_seed"] for r in bench}


def hash_for(*a):
    return int.from_bytes(sha256(("P78-frozen-20261127-v1:"+":".join(map(str,a))).encode()).digest()[:8],"big")


def requests(k,n):
    from data45 import get
    assert n%20==0
    history=historical_seeds()
    if k=="test":
        assert (OUT/"manifests/P78_checkpoint_selection.sha256").exists()
        history|={r["rng"] for r in roster("dev")}
    val=sorted(get("A_val"),key=lambda q:hash_for(k,"system",q["group"]))
    result=[]
    audited=[]
    for g in range(n//20):
        j=0
        rng=hash_for(k,"draw",g,j)%(2**32)
        while rng in history:
            j+=1
            rng=hash_for(k,"draw",g,j)%(2**32)
        history.add(rng)
        audited.append(dict(batch=g,rng=rng,nonce=j))
        for i in range(20):
            rec=val[g*4+i//5]
            pos=len(result)
            result.append(dict(candidate_id=pos,request_id=f"P78-{k.upper()}-{pos:04}",batch_id=g,
                crystal_group=f"P78-{k}-{g:02}",rng=rng,target_system=rec["system"],
                validation_prompt_source=rec["group"],condition={"formation_energy_per_atom":-1.}))
    return result,audited


def phase_lock(k,n,cases):
    root=phase(k)
    path=OUT/"manifests"/f"{k}_requests.json"
    assert not path.exists()
    rows,seeds=requests(k,n)
    dump(path,rows)
    dump(OUT/"manifests"/f"{k}_seed_audit.json",seeds)
    dump(root/"configs/cases.json",cases)
    dump(root/"configs/execution_lock.json",dict(requests_per_case=n,roster_sha256=sha(path),
         params=read(OLD/"configs/execution_lock.json")["parameters"],evaluation="P76-R ALIGNN/P0; P77 E2 and P65 E3"))
    (root/"reconstruction").mkdir(exist_ok=True)
    (root/"runtime").mkdir(exist_ok=True)


def prepare_dev():
    caps=dict(total_gpu_s=3600,triangle_bootstrap_reps=4000,bootstrap_seed=760278,
              n_dev=100,n_test_preferred=500,strict_dev_guard_pp=5.,tie_gap_pp=1.,
              joint_min_pp=3.,noninferiority_pp=2.,training_cost_min_relative=.20,training_seed=45042)
    dump(OUT/"configs/execution_lock.json",caps)
    cases={"A0s0000":{"arm":"A0","step":0,"temperature":.9}}
    for a in ARMS:
        for s in STEPS[1:]:
            cases[case(a,s)]=dict(arm=a,step=s,temperature=.9,sha256=asset_id(a,s))
    phase_lock("dev",caps["n_dev"],cases)
    print("Frozen development",len(cases),caps["n_dev"])


if __name__=="__main__":
    prepare_dev()
