"""Check original asset locks and validate the complete new data lineage."""
from collections import Counter, defaultdict
import hashlib

import numpy as np
from core113 import *
from select113 import G, eligible, selected
from request_state_manager import stream


def full(stage):
    root=D/stage
    g=read(root/"generation_receipt.json")
    check(root/"generated.json",g["generated_sha256"])
    raw=read(root/"generated.json")
    pool=read(root/"pools.json")
    sels=read(root/"eight_group_selection.json")
    stacks={(x["target"],x["seed"],x["group"]):x for x in sels}
    expected=1024 if stage=="pilot" else 9984
    assert len(raw)==g["requests"]==expected==len(pool)*8==len(sels)*4
    e=read(root/"evaluation/work/endpoint_records.json")
    keys={x["row_id"]:x for x in e}
    assert len(e)==len(keys)==len(raw)
    tapes=defaultdict(list)
    for r in raw:
        assert r["record_id"] in keys and r["token_ids"]==keys[r["record_id"]]["token_ids"]
        tapes[r["rng_stream_id"]].append((r["policy"],r["rng"],r["tape_sha256"]))
    tape_recheck={}
    for r in raw:
        if r["rng_stream_id"] not in tape_recheck:
            tape_recheck[r["rng_stream_id"]]=hashlib.sha256(stream(r).astype("<f8").tobytes()).hexdigest()
        assert r["tape_sha256"]==tape_recheck[r["rng_stream_id"]]
    assert len({x for x in tape_recheck.values()})==len(tape_recheck)
    assert len(tapes)*4==len(raw) and all({p[0] for p in a}==set(ARMS) and len(a)==4 and
                    len({p[1:] for p in a})==1 for a in tapes.values())
    cifs={}
    for r in e:
        q=r["geometry"]
        if q["cif"]:
            if q["cif"] in cifs:
                assert cifs[q["cif"]]==q["cif_sha256"]
            else:
                check(q["cif"],q["cif_sha256"])
                cifs[q["cif"]]=q["cif_sha256"]
        if q["structure_json"]:
            check(q["structure_json"],q["structure_sha256"])
    for p in pool:
        assert len(p["rows"])==8
        for code,(model,method) in G.items():
            if model!=p["policy"]:
                continue
            r=stacks[p["target_id"],p["seed"],code]
            idx, steps=selected(p,method)
            assert r["selected_draws"]==idx and r["selected_ids"]==[p["rows"][i]["id"] for i in idx]
            assert r["quality_fallback"]==sum(x["reason"]=="quality-fallback" for x in steps)
            assert r["eligible_n"]==sum(eligible(q) for q in p["rows"])
    path=root/"fingerprints.npz"
    check(path,read(root/"metric_receipt.json")["fp_sha"])
    validations=[]
    for timing in g["timings"]:
        name=f'{timing["model"]["training_seed"]}_{timing["model"]["method"]}_teacher'
        data=root/f"{name}.npz"
        check(data,timing["teacher"]["sha256"])
        layout=read(data.with_suffix(".json"))
        with np.load(data,allow_pickle=False) as arr:
            assert len(layout)==timing["teacher"]["n"]==len(arr["offsets"])-1
            assert len(arr["t1"])==arr["offsets"][-1] and np.isfinite(arr["t1"]).all()
            slots=set(arr.files)
            m=timing["model"]["method"]
            assert ("t2" in slots)==("K2" in m) and ("pointer" in slots)==("PRA" in m)
            assert ("gate" in slots)==("PRA" in m)
        validations.append(dict(model=m,teacher_groups=len(layout),NPZ_sha256=sha(data)))
    lease=read(M/("test_completed_lease.json" if stage=="test" else "pilot_lease.json"))
    assert lease["status"]=="PASS" and lease["device_released"]
    return dict(requests=len(raw),same_stream_groups=len(tapes),verified_unique_cifs=len(cifs),
                selected_cells=len(sels),diagnostics=validations,billed_gpu_h=lease["gpu_h"])


def main():
    protocol()
    checklist(H,M/"gpu_infrastructure_recovery.sha256")
    checklist(H,M/"continuation_sources.sha256")
    lock=read(M/"experiment_lock.json")
    for p,d in lock["files"].items():
        check(p,d)
    for r in lock["models"]:
        check(r["path"],r["sha256"])
    for stage,d in lock["rosters"].items():
        check(M/f"{stage}_targets.json",d)
    result={x:full(x) for x in ("pilot","test")}
    assert sum(x["billed_gpu_h"] for x in result.values())<=1
    save(M/"delivery_verification.json",dict(status="PASS",stages=result))
    print(result,flush=True)


if __name__=="__main__":
    main()
