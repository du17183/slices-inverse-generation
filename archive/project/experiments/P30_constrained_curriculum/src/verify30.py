"""Validate coverage, locked history, resources and result identity."""
from collections import Counter
from pathlib import Path
import subprocess

from io30 import A,ARMS,B,D,HERE,MODES,P16,P17,P22,P27,P28,P29,ROOT,SEEDS,digest,dump,read,rows
from readout28 import decode_completion


def lock(path,directory):
    subprocess.run(["sha256sum","--quiet","-c",str(path)],cwd=directory,check=True)


def member(path,archive):
    prefix=path.relative_to(archive)
    with (archive/"SHA256SUMS").open() as manifest:
        expected=[r.split("  ",1)[0] for r in manifest if
                  Path(r.rstrip("\n").split("  ",1)[-1])==prefix]
    assert len(expected)==1 and digest(path)==expected[0],str(path)


def validate_group(raw,finished):
    observed={r["sample_id"]:r for r in finished}
    assert len(observed)==len(raw)==len(finished)
    for r in raw:
        x=observed[r["sample_id"]]
        compare=("token_ids","rng_seed","condition","target_system","weight_sha")
        assert all(r[k]==x[k] for k in compare)
        body,end,status=decode_completion(r["token_ids"])
        assert (r["slices"],r["first_eos"],r["readout_status"])==(body or "",end,status)
        if x["full_reconstruction"]:
            file=Path(x["evidence_dir"])/x["structure_json"]
            assert file.is_file() and file.with_suffix(".cif").is_file()
    return set(observed)


def compare_sweep():
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    stages=A/"data/scaling"
    ref={r["sample_id"]:r for r in read(stages/"1/outcomes.json")}
    tool=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    report=[]
    for number in D["worker_sweep"]:
        q=read(stages/str(number)/"outcomes.json")
        common=[(ref[r["sample_id"]],r) for r in q if r["full_reconstruction"] and ref[r["sample_id"]]["full_reconstruction"]]
        exact=0
        matched=0
        error=0.
        diff=[]
        for a,b in common:
            left=Path(a["evidence_dir"])/a["structure_json"]
            right=Path(b["evidence_dir"])/b["structure_json"]
            error=max(error,abs(a["energy_per_atom_eV"]-b["energy_per_atom_eV"]))
            if digest(left)==digest(right):
                exact+=1
                matched+=1
            else:
                x,y=(Structure.from_dict(read(p)) for p in (left,right))
                if tool.fit(x,y) and tool.fit(y,x):
                    matched+=1
                else:
                    diff.append(a["sample_id"])
        report.append(dict(workers=number,common_full_endpoints=len(common),exact_endpoint_json=exact,
                           bidirectional_matched=matched,max_energy_abs_ev_atom=error,mismatches=diff))
    return report


def run():
    lock("config/preregistered.sha256",HERE)
    lock("config/A_retry_code.sha256",HERE)
    locked=[]
    for archive,paths in (
        (P16,("src/generate.py","src/policies.py","configs/design.json")),
        (P22,("src/eos_analysis.py","data/eos_difficulty.json","data/eos_predictors.csv")),
        (P27,("data_manifest/A_train.csv","data_manifest/A_val.csv","data_manifest/data_lock.json")),
        (P28,("src/readout28.py","data/proxy_audit.json")),
        (P29,("reports/P29_decision.md","data/eos_gate.json"))):
        for rel in paths:
            path=archive/rel
            member(path,archive)
            locked.append(dict(path=str(path.relative_to(ROOT)),sha=digest(path)))
    assert read(HERE/"data/mask_gate.json")["pass_gate"]
    assert read(HERE/"data/difficulty_receipt.json")["passed"]
    assert read(B/"pilot_gate.json")["passed"]
    assert all((r/"logs/gpu_exit.txt").read_text().strip()=="0" for r in (A,B))
    assert all(not (r/"logs/gpu_processes_after.csv").read_text().strip() for r in (A,B))
    previous=set()
    a_count={}
    plan=read(P16/"configs/design.json")
    original={b["rng"] for b in plan["blocks"]}
    for arm in ARMS:
        source=A/"runs"/arm
        records=[r for p in sorted(source.glob("*/raw.json")) for r in read(p)]
        assert len(records)==300 and len({(r["task"],r["train_seed"]) for r in records})==9
        assert original.isdisjoint({r["rng_seed"] for r in records})
        ids=validate_group(records,read(source/"outcomes.json"))
        assert previous.isdisjoint(ids)
        previous.update(ids)
        a_count[arm]=len(ids)
    b_count={}
    for s in SEEDS:
        col=[]
        for arm in D["B_arms"]:
            path=B/"runs"/str(s)/arm
            run=read(path/"train_receipt.json")
            assert run["updates"]==D["updates"] and digest(path/"model.pt")==run["weight_sha"]
            assert digest(ROOT/run["initial_source"]["source"])==run["initial_source"]["sha256"]
            batches=rows(path/"training.csv")
            assert len(batches)==D["updates"] and int(sum(int(r["targets"]) for r in batches))==run["tokens"]
            assert len(rows(path/"gpu_batches.csv"))==20
            col.append((run["exposures"],run["tokens"],run["padded"],run["initial_source"]["sha256"]))
            gen=read(path/"raw_all.json")
            assert all(r["weight_sha"]==run["weight_sha"] for r in gen)
            assert Counter(x["arm"] for x in gen)=={m:100 for m in MODES}
            ids=validate_group(gen,read(path/"evaluation/outcomes.json"))
            assert previous.isdisjoint(ids)
            previous.update(ids)
            b_count[f"{s}:{arm}"]=len(ids)
        assert len(set(col))==1
    assert len(previous)==3600
    assert {x["workers"] for x in read(A/"data/worker_sweep.json")}==set(D["worker_sweep"])
    dump(HERE/"data/integrity.json",dict(passed=True,unmodified_history=locked,A=a_count,B=b_count,
          unique_request_ids=len(previous),gpu_resources_released=True,worker_endpoint_replay=compare_sweep()))
    print("INTEGRITY PASS",len(previous),flush=True)

if __name__=="__main__":
    run()
