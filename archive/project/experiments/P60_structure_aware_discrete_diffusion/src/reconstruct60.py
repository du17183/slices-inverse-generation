"""Frozen SLI2Cry + NequIP evaluation in a strict CPU worker pool."""
import argparse
import os
import time
from collections import Counter

from common60 import EXP, HERE, load, dump, sha
from pipeline30 import Pipeline, choose_cpus

CFG=load("configs/generation.json")


def wait_for(file,scope):
    cutoff=time.monotonic()+10800
    while not file.is_file():
        receipt=HERE/"metrics"/f"{'generate' if scope=='main' else 'smoke'}_gpu_lease.tsv"
        if receipt.exists():
            status=receipt.read_text().splitlines()[-1].split("\t")[-1]
            if status!="0":
                raise RuntimeError(f"Incomplete GPU input: {file.name} ({status})")
        if (HERE/"STOP").exists() or time.monotonic()>cutoff:
            raise TimeoutError(f"No input yet: {file.name}")
        time.sleep(.5)


def run(scope):
    if os.environ["CUDA_VISIBLE_DEVICES"]!="":
        raise RuntimeError("CPU worker requires hidden CUDA")
    folder=HERE/"reconstruction"/scope
    folder.mkdir(exist_ok=False)
    cpus=choose_cpus(CFG["cpu_offset"],CFG["cpu_workers"])
    assert len(cpus)==CFG["cpu_workers"]
    os.sched_setaffinity(0,cpus)
    modelcache=EXP.parent/"runtime/cache/slices_nequip"
    import shutil
    expected=dict(S="19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b",
                  L="d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e")
    for label,sig in expected.items():
        name=f"NequIP-OAM-{label}-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth"
        output=HERE/".runtime/models"/name
        if not output.exists():
            shutil.copyfile(modelcache/name,output)
        assert sha(output)==sig
    cfg=load(f"manifests/requests_{scope}.json")
    count=(len(cfg)+CFG["batch"]-1)//CFG["batch"]
    began=time.monotonic()
    processed=0
    arms=["B0","B1","B2","B3","B4","B5","B6","C0"]
    loaded_blocks=set()
    sizes=Counter()
    phasepaths=[f"generation/{scope}/block_{i:03d}.json" for i in range(count)]
    if scope=="main":
        phasepaths.append("generation/main/reference_m0.json")
    pool=Pipeline(folder/"scratch",len(cpus),len(cpus)*4,cpus)
    try:
        # Batch evaluation across arms minimizes worker idle under a fixed pool.
        # Drain at each two-block window so raw outputs are archived continuously.
        for start in range(0,len(phasepaths),2):
            frames=[]
            for path in phasepaths[start:start+2]:
                wait_for(HERE/path,scope)
                frame=load(path)
                frames.append(frame)
            for frame in frames:
                for arm,(rows,timing) in frame.items():
                    where=folder/f"{arm}_block_{rows[0]['block']:03d}"
                    for row in rows:
                        pool.send(where,row)
            outcomes=pool.drain()
            assert len(outcomes)==sum(len(v[0]) for fr in frames for v in fr.values())
            d={}
            for record in outcomes:
                tag=f"{record['arm']}_{record['block']:03d}"
                d.setdefault(tag,[]).append(record)
                sizes[record["arm"]]+=1
            for tag,rs in d.items():
                assert len(set(x["request_id"] for x in rs))==len(rs)
                dump(f"reconstruction/{scope}/{tag}.json",sorted(rs,key=lambda r:r["candidate_id"]))
            processed+=len(outcomes)
            print(start,processed,{k:sum(x["reasonable"] for x in v) for k,v in d.items()},flush=True)
    finally:
        pool.close()
    assert all(sizes[k]==len(cfg) for k in arms)
    receipt=dict(sizes=sizes,elapsed_s=time.monotonic()-began,cpu_workers=len(cpus),cpu_affinity=cpus,warm_s=pool.warm_seconds)
    if scope=="smoke":
        b3=[r for p in folder.glob("B3_*.json") for r in load(p)]
        b0=[r for p in folder.glob("B0_*.json") for r in load(p)]
        base_ok=sum(r["reasonable"] for r in b0)
        edited_ok=sum(r["reasonable"] for r in b3)
        fixed=all(r.get("fixed_token_ok") in (True,None) for r in b3)
        receipt.update(status="PASS" if bool(base_ok and edited_ok and fixed) else "STOP",
                       smoke_B0_reasonable=base_ok,smoke_B3_reasonable=edited_ok,fixed_contract=fixed)
    else:
        receipt["status"]="PASS"
    dump(f"metrics/{scope}_reconstruction.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("scope",choices=("smoke","main"))
    run(cli.parse_args().scope)
