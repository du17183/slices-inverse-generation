"""Freeze the three independent seed tapes and all request manifests."""
from pathlib import Path
from itertools import chain
import os,re,shutil,sys
from hashlib import sha256

from core86 import read,dump,sha

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
P92=EXP/"P92_structured_transformer_architecture"
SEEDS=(9301,9302,9303)
ARMS=("MLE","K2","PRA","PRA-K2")
STEPS=(0,250,500,1000,1500,2000)
CARDS={0:"GPU-REDACTED",6:"GPU-REDACTED"}
PHASE_N={"dev":200,"test":500,"budget":100}
AUTH=dict(host="compute-2",cards={str(k):v for k,v in CARDS.items()},shared=True,max_gpu_seconds=21600,
          protocol=str(ROOT/"manifests/user_protocol.md"))
PATHS={
    "p92model":"src/models92.py","p92config":"runs/9201/configs/protocol.json","p92pra":"runs/9201/training/PRA/step_2000.pt",
    "p92k2":"runs/9201/training/K2/step_2000.pt","p92test":"runs/9201/manifests/test_requests.json",
    "p92pointer":"reports/P92_pointer_attention.md","p92main":"reports/P92_final_decision.md",
    "p92training":"reports/P92_training_results.md","p92gen":"reports/P92_generation_results.md","p92integration":"reports/P92_P89_integration.md",
}


def absolute_lock(name, paths):
    name.write_text("".join(f"{sha(p)}  {p}\n" for p in paths))


def verify(lock,root=ROOT):
    for line in lock.read_text().splitlines():
        h,f=line.split("  ",1)
        assert sha(root/f)==h,(lock,f)


def uid(*fields):
    return int.from_bytes(sha256(("P93-20261128-v1:"+":".join(map(str,fields))).encode()).digest()[:8],"big")


def upstream():
    import models92, mtp45, arch46, data45, generate86, stats86, constraints, sample30, train79, model, core82
    lock=dict(line.split("  ",1)[::-1] for line in (P92/"SHA256SUMS").read_text().splitlines())
    files={str(P92/x):lock[x] for x in PATHS.values()}
    assert Path(models92.__file__).resolve()==P92/"src/models92.py"
    for m in (models92,mtp45,arch46,data45,generate86,stats86,constraints,sample30,train79,model,core82):
        p=Path(m.__file__).resolve()
        files.setdefault(str(p),sha(p))
    for prefix, names in {
        "P82":("P82_protocol.md","P82_multitarget_condition_control.md"),
        "P83":("P83_protocol.md","P83_equal_time_results.md","P83_final_decision.md"),
        "P87":("P87_three_seed_results.md","P87_equal_budget_and_cost.md"),
        "P89":("P89_final_decision.md",),
    }.items():
        stage=next(EXP.glob(prefix+"_*"))
        for name in names:
            p=stage/"reports"/name
            files[str(p)]=sha(p)
    for fn,expected in files.items():
        assert sha(Path(fn))==expected,fn
    dump(ROOT/"manifests/upstream_sha.json",files)
    for m in (models92,mtp45,arch46,data45,constraints):
        p=Path(m.__file__).resolve()
        shutil.copyfile(p,ROOT/"sources"/p.name)
    import subprocess
    project=EXP.parent
    commits={}
    for path in (project,project/"repositories/SLICES-v4.0.2"):
        proc=subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],text=True,capture_output=True)
        commits[str(path)]=proc.stdout.strip() if proc.returncode==0 else dict(status="not_git",detail=proc.stderr.strip())
    dump(ROOT/"manifests/git_identity.json",commits)
    return files


def seed_audit():
    from panels82 import occupied_seed_values
    previous=set(occupied_seed_values())
    seeds=set()
    visited=set()
    def scan(z):
        if isinstance(z,dict):
            for k,v in z.items():
                if k in {"seed","seeds","train_seed","training_seed","train_seeds","training_seeds","optimization_seed"}:
                    a=v if isinstance(v,list) else [v]
                    seeds.update(x for x in a if type(x) is int)
                if k=="rng" and type(v) is int:
                    previous.add(v)
                if isinstance(v,(dict,list)):
                    scan(v)
        elif isinstance(z,list):
            for v in z:
                if isinstance(v,(dict,list)):
                    scan(v)
    errors=[]
    for folder in sorted(EXP.glob("P*")):
        ident=re.match(r"P(\d+)",folder.name)
        if not ident or not 14<=int(ident[1])<=92:
            continue
        bases=[folder,*sorted((folder/"runs").glob("[0-9]*"))]
        for base in bases:
            for rel,globs in (("config",("*.json",)),("configs",("*.json",)),
                           ("manifests",("*requests*.json","*seed*.json","*lock.json","*identity.json"))):
                for pat in globs:
                    visited.update((base/rel).glob(pat))
        for f in chain(folder.glob("train*/**/done.json"),folder.glob("runs/[0-9]*/training/*/done.json")):
            visited.add(f)
    for f in sorted(visited):
        try: scan(read(f))
        except (ValueError,OSError) as e: errors.append(dict(path=str(f),exception=str(e)))
    assert not set(SEEDS)&seeds,(set(SEEDS)&seeds)
    dump(ROOT/"manifests/seed_audit.json",dict(new_training_seeds=SEEDS,observed_training_identity_values=sorted(seeds),
         files=[str(p.relative_to(EXP)) for p in sorted(visited)],errors=errors,occupied_sampling_seeds=len(previous)))
    return previous


def freeze(seed,previous,entries):
    from data45 import START, START_SHA, STOI
    import core82
    import train79
    source=P92/"runs/9201/manifests"
    ident=read(source/"input_identity.json")
    origin=Path(ident["validation_path"])
    assert sha(START)==START_SHA==ident["start_sha256"]
    assert sha(core82.P81/"manifests/D20000_rows.json")==ident["D20000_sha256"]
    assert sha(origin)==ident["validation_sha256"] and ident["vocab"]==STOI and len(STOI)==183
    val=read(origin)
    assert {x["group"] for x in val}.isdisjoint(x["group"] for x in core82.rows(20000))
    run=ROOT/"runs"/str(seed)
    for k in ("manifests","logs","runtime","configs"): (run/k).mkdir(parents=True,exist_ok=True)
    core82.OUT=run
    core82.balance(20000,seed)
    tape,record=core82.tape(20000,seed)
    assert tape.shape==(2000,32)
    flip=seed==9302
    cfg=dict(seed=seed,arms=ARMS,target=-1.,temperature=.9,top_k=50,top_p=.9,window=415,halfwidth=.35,
             training_cards=dict(zip(ARMS,(6,0,6,0) if flip else (0,6,0,6))),train_options=train79.OPTIONS,
             batch=32,max_updates=2000,steps=STEPS,main_tokens=2_000_000,full_clock=120.,full_clock_tolerance_s=2.,
             no_warmup=True,boot_seed=seed*100+41,reps=4000,authorization=AUTH)
    dump(run/"configs/protocol.json",cfg)
    for name in ("common_reference.json","composition_ridge_identity.json","P81_supervised_data_manifest.csv","P81_nested_splits.json"):
        shutil.copyfile(source/name,run/"manifests"/name)
    dump(run/"manifests/input_identity.json",ident|dict(train_seed=seed,tape_sha256=record["tape_sha256"]))
    pool=sorted(val,key=lambda r:uid(seed,"condition",r["group"]))
    assert len(pool)>=sum(PHASE_N.values())//5
    shift=0
    for phase,n in PHASE_N.items():
        requests=[]
        for b in range(n//20):
            i=0
            while (rng:=uid(seed,phase,b,i)%2**32) in previous:
                i+=1
            previous.add(rng)
            for s in range(20):
                index=20*b+s
                q=pool[shift+index//5]
                requests.append(dict(candidate_id=index,request_id=f"P93-{seed}-{phase}-{index:04d}",batch_id=b,rng=rng,target_system=q["system"],
                    validation_prompt_source=q["group"],crystal_group=f"P93-{seed}-{phase}-{b:03d}",condition={"formation_energy_per_atom":-1.}))
        shift+=n//5
        dump(run/"manifests"/f"{phase}_source_requests.json",requests)
    dump(run/"manifests/upstream_sha.json",entries)
    check=[run/"configs/protocol.json",ROOT/"reports/P93_protocol.md",ROOT/"manifests/user_protocol.md"]
    check+=list((run/"manifests").glob("*.npy"))+list((run/"manifests").glob("*.json"))
    check+=[Path(x) for x in entries if x.endswith(".py")]
    check+=[ROOT/"src"/x for x in ("combination.py","prep.py","train93.py","entry.py","dispatch93.py","contracts.py","env.sh")]
    absolute_lock(run/"manifests/freeze.sha256",sorted(set(check)))
    print("FROZEN",seed,record["tape_sha256"],flush=True)


def bind(seed):
    import core82, core86
    run=ROOT/"runs"/str(seed)
    cfg=read(run/"configs/protocol.json")
    assert seed in SEEDS and cfg["seed"]==seed
    core82.OUT=run
    core86.OUT,core86.SEED,core86.AUTH,core86.METHODS=run,seed,AUTH|{"training_cards":cfg["training_cards"]},ARMS
    core86.BOOT,core86.BOOT_SEED=cfg["reps"],cfg["boot_seed"]
    core86.manifest.cache_clear()
    core86.roster.cache_clear()
    return run,cfg


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify(ROOT/"manifests/protocol_top.sha256")
    files=upstream()
    occ=seed_audit()
    for seed in SEEDS: freeze(seed,occ,files)
