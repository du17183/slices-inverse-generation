"""Verify paired manifests, snapshots, per-request structure/evaluator links and resource accounting."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
import math

from common81 import BOOT,OUT,P65,P79,P80,ROOT,SEED,STEPS,TOKEN_CAP,arms,arm_size,data,dump,fields,read,sha,sizes
from panel81 import PHASES,manifest,roster,make_roster
from report81 import read_budget
import numpy as np


def check_hash_file(path,parent):
    checked=0
    for line in path.read_text().splitlines():
        h,name=line.split("  ",1)
        assert sha(parent/name)==h,name
        checked+=1
    return checked


def check_data():
    rows=fields(OUT/"manifests/P81_supervised_data_manifest.csv")
    assert len(rows)==24668 and len(set(q["structure_identity"] for q in rows))==len(rows)
    ok={r["structure_identity"]:r for r in rows if r["admitted_train"]=="True"}
    protected=fields(P65/"p0_validation/holdout_admission.csv")
    val=read(P79/"manifests/validation_rows.json")
    assert len(ok)==24522 and all(r["source_split"]=="train" for r in ok.values())
    assert all(math.isfinite(float(q["formation_energy_per_atom"])) and math.isfinite(float(q["band_gap"])) for q in rows)
    assert all(q["c2_replay"]=="PASS" for q in rows)
    assert len({q["material_id"] for q in ok.values()})==len(ok)
    blocked={r["structure_id"] for r in fields(OUT/"manifests/protected_matches.csv")}
    assert blocked and not blocked&{r["structure_id"] for r in ok.values()}
    previous=set()
    for n in sizes():
        q,order,record=data(n)
        g={r["group"] for r in q}
        assert g<=ok.keys() and previous<g and len(g)==n
        assert not g&{v["group"] for v in val}
        assert not {ok[k]["material_id"] for k in g}&{r.get("material") for r in protected}
        assert sum(len(q[idx]["ids"])-1 for idx in order[:record["step"]].ravel())==TOKEN_CAP
        previous=g
    check_hash_file(OUT/"manifests/data_freeze.sha256",OUT)
    check_hash_file(OUT/"manifests/legacy_lineage.sha256",ROOT)
    return dict(eligible=len(ok),dual_fields=len(rows),blocked_protected_ids=sorted(blocked),scales=sizes())


def check_train():
    assert read(OUT/"configs/compute_lock.json")["cap_s"]==14400
    results={}
    for a in arms():
        p=OUT/"training"/a
        q=read(p/"done.json")
        assert q["n"]==arm_size(a) and q["token_snapshot"]["totals"]["tokens"]==TOKEN_CAP
        assert q["clock_snapshot"]["totals"]["gpu_event_s"]>=60
        assert q["totals"]["exposures"]==STEPS[-1]*32
        results[a]=[(x.name,x.stat().st_size) for x in sorted(p.glob("*.pt"))]
        assert len(results[a])==len(STEPS)+3 and all(x[1]>(10<<20) for x in results[a])
    for name in ("training_freeze","evaluation_pipeline","decision_rules","selection"):
        check_hash_file(OUT/f"manifests/{name}.sha256",OUT)
    return results


@cache
def checked_weight(path,expected):
    assert sha(path)==expected,path
    return True


def check_case(root,arm,c,rq):
    expected_alignn="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"
    assert checked_weight(Path(c["path"]),c["sha256"])
    d=root/"generation"/arm
    reports=[r for f in sorted(d.glob("block_*.json")) for r in read(f)["records"]]
    assert len(reports)==len(rq)==read(d/"done.json")["count"]
    records=read(root/"analysis"/f"rows_{arm}.json")
    assert len(records)==len(rq)
    counts=Counter()
    for i,(q,z,w) in enumerate(zip(rq,reports,records,strict=True)):
        assert q["request_id"]==z["request_id"]==w["request"] and z["sample_id"]==w["id"]
        assert q["candidate_id"]==i==z["candidate_id"] and z["checkpoint_sha"]==c["sha256"]
        assert z["condition"]==q["condition"] and z["temperature"]==c["temperature"]
        assert z["rng_seed"]==q["rng"] and z["target_system"]==q["target_system"]
        r=read(root/"reconstruction/results"/arm/f"{i:04d}.json")
        s=read(root/"evaluators/alignn"/arm/f"{i:04d}.json")
        assert z["sample_id"]==r["sample_id"]==s["sample_id"] and s["weights_sha"]==expected_alignn
        assert s["prediction"]==w["ALIGNN"]
        if r["reasonable"]:
            ev=Path(r["evidence_dir"])
            assert r["structure_json"] and (ev/r["structure_json"]).is_file()
            assert (ev/Path(r["structure_json"]).with_suffix(".cif")).is_file()
            counts["reasonable_structure_files"]+=1
        counts["requests"]+=1
        if s["prediction"] is not None:
            assert math.isfinite(s["prediction"]) and w["reasonable"]
            counts["ALIGNN_success"]+=1
        if w["P0"] is not None:
            assert math.isfinite(w["P0"])
            counts["P0_success"]+=1
        counts["reconstruct_"+w["status"]]+=1
    return counts


def check_panels():
    seeds=set()
    output={}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for phase in PHASES:
            root=OUT/phase
            owners=manifest(phase)
            rq=roster(phase)
            sample_seeds={r["rng"] for r in rq}
            assert len(sample_seeds)==len(rq)//20 and not sample_seeds&seeds
            seeds.update(sample_seeds)
            assert rq==make_roster(phase,len(rq))
            check_hash_file(OUT/f"manifests/{phase}_freeze.sha256",OUT)
            pending=[pool.submit(check_case,root,arm,c,rq) for arm,c in owners.items()]
            counts=Counter()
            for job in pending:
                counts.update(job.result())
            with np.load(root/"analysis/boot_tapes.npz",allow_pickle=False) as boots:
                for arm in owners:
                    for m in ("ALIGNN","P0"):
                        assert all(boots[f"{arm}/{m}/{k}"].shape==(BOOT,) for k in ("reasonable","unique","novel","hits","joint"))
            assert counts["requests"]==len(owners)*len(rq)
            out=read(root/"analysis/cpu_receipt.json")
            assert out["cases"]==len(owners)
            output[phase]=dict(cases=len(owners),n_per_case=len(rq),counts=counts)
            print("INTEGRITY",phase,counts["requests"],flush=True)
    return output


def main():
    a=check_data()
    b=check_train()
    c=check_panels()
    d=read_budget()
    hardware={}
    for q in d:
        hardware[q["work"][-1]]=q["card"]
    if (OUT/"manifests/multi_gpu_amendment.sha256").exists():
        check_hash_file(OUT/"manifests/multi_gpu_amendment.sha256",OUT)
        assert {k:hardware[k] for k in ("dev","test","matched","response")}==dict(dev=0,test=0,matched=5,response=7)
    path=OUT/"manifests/integrity_receipt.json"
    dump(path,dict(data=a,training=b,evaluation=c,cards=sorted(set(hardware.values())),phases_and_devices=hardware,host="compute-2",gpu_h=sum(r["wall_s"] for r in d)/3600,
                   training_seed=SEED,status="PASS"))
    print(path,flush=True)

if __name__=="__main__":
    main()
