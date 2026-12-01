"""Recover the frozen data and seed tape, preserving earlier evidence."""
from pathlib import Path
from shutil import copyfile
import re

from common91 import *
import core82
from data45 import START, START_SHA, STOI
from panels82 import occupied_seed_values

def run():
    verify(D/"protocol.sha256")
    meta=read(OLD/"manifests/input_identity.json")
    assert sha(START)==START_SHA==meta["start_sha256"] and len(STOI)==183 and STOI==meta["vocab"]
    assert sha(core82.P81/"manifests/D20000_rows.json")==meta["D20000_sha256"]
    assert sha(Path(meta["validation_path"]))==meta["validation_sha256"]
    data=core82.rows(20000)
    assert set(x["group"] for x in data).isdisjoint(q["group"] for q in read(Path(meta["validation_path"])))
    paths=set()
    occ=set(occupied_seed_values())
    recorded=set()
    for base in sorted(EXP.glob("P*")):
        m=re.match(r"P(\d+)",base.name)
        if not m or not 14<=int(m[1])<=90:
            continue
        locs=[base,*sorted((base/"runs").glob("[0-9]*"))]
        for folder in locs:
            for dir_,patterns in (("manifests",("*requests.json","*lock.json","*identity.json")),("configs",("*.json",)),("config",("*.json",))):
                for pattern in patterns:
                    paths.update((folder/dir_).glob(pattern))
    def walk(z):
        if isinstance(z,dict):
            for k,v in z.items():
                if k in ("train_seed","training_seed","optimization_seed","seed","seeds","train_seeds","training_seeds"):
                    members=v if isinstance(v,list) else [v]
                    for a in members:
                        if isinstance(a,int):
                            recorded.add(a)
                if k=="rng" and isinstance(v,int):
                    occ.add(v)
                if isinstance(v,(dict,list)):
                    walk(v)
        elif isinstance(z,list):
            for a in z:
                if isinstance(a,(list,dict)):
                    walk(a)
    errs=[]
    for file in sorted(paths):
        try:
            walk(read(file))
        except (ValueError,OSError) as e:
            errs.append([str(file),str(e)])
    assert SEED not in recorded,(SEED,recorded)
    core82.OUT=ROOT
    core82.balance(20000,SEED)
    _,lock=core82.tape(20000,SEED)
    for f in ("common_reference.json","composition_ridge_identity.json","P81_supervised_data_manifest.csv","P81_nested_splits.json"):
        copyfile(OLD/"manifests"/f,D/f)
    dump(D/"input_identity.json",meta|dict(train_seed=SEED,tape_sha256=lock["tape_sha256"]))
    pool=read(Path(meta["validation_path"]))
    order=sorted(pool,key=lambda r:uid("source-condition",r["group"]))
    nold=len(occ)
    prompt_offset=0
    for phase,n in (("dev",C["dev_n"]),("test",C["formal_n"])):
        rows=[]
        for j in range(n//20):
            attempt=0
            while (rng:=uid(phase,j,attempt)%2**32) in occ:
                attempt+=1
            occ.add(rng)
            gap=f"P91-{SEED}-{phase}"
            for i in range(20):
                k=20*j+i
                q=order[prompt_offset+4*j+i//5]
                rows.append(dict(candidate_id=k,request_id=f"{gap}-{k:04}",batch_id=j,rng=rng,target_system=q["system"],
                    crystal_group=f"{gap}-{j:03}",condition={"formation_energy_per_atom":C["target"]},validation_prompt_source=q["group"]))
        prompt_offset+=n//5
        dump(D/f"{phase}_source_requests.json",rows)
    dump(D/"seed_audit.json",dict(seed=SEED,files_checked=[str(x.relative_to(EXP)) for x in sorted(paths)],parse_errors=errs,
        observed_other_seeds=sorted(recorded),old_sampling_rng=nold,new_rng=len(occ)-nold,dev_test_prompt_groups_disjoint=True))
    dep=[]
    dependencies={OLD:("src/architecture86.py","src/generate86.py","src/stats86.py","manifests/input_identity.json","reports/P86_final_decision.md"),
        PREV:("src/train88.py","src/lease88.py","reports/P88_final_decision.md"),
        EXP/"P87_positive_transformer_candidate_replication":("src/train87_impl.py","reports/P87_final_decision.md")}
    for root,names in dependencies.items():
        h={f:x for x,f in (l.split("  ",1) for l in (root/"SHA256SUMS").read_text().splitlines())}
        for f in names:
            assert sha(root/f)==h[f]
            dep.append(dict(path=str(root/f),sha=h[f]))
    dump(D/"upstream_sha.json",dep)
    freeze(D/"data_freeze.sha256",set([*D.glob("D20000*"),*D.glob("*source_requests.json"),D/"seed_audit.json",D/"input_identity.json",
          D/"common_reference.json",D/"composition_ridge_identity.json",D/"upstream_sha.json"]))
    print("DATA SEALED",len(paths),len(occ)-nold,lock["tape_sha256"],flush=True)

if __name__=="__main__":
    run()
