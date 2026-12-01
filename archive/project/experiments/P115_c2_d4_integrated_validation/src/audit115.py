"""Read-only history admission, request sealing, and C2 selector replay."""
from itertools import product
from select111 import measure,take

from core115 import *


def stage_admit(stage,lock):
    old=P113/"data"/stage
    conditions=read(P113/f"manifests/{stage}_targets.json")
    assert sha(P113/f"manifests/{stage}_targets.json")==lock["rosters"][stage]
    targets={x["target_id"]:x for x in conditions}
    assert len(targets)==(32 if stage=="pilot" else 104) and len({x["composition"] for x in conditions})==len(targets)
    seeds=(9301,) if stage=="pilot" else SEEDS
    old_raw=[x for x in read(old/"generated.json") if x["method"]=="MLE"]
    requests=[]
    raw={}
    for x in old_raw:
        assert x["training_seed"]==x["sampling_seed"] in seeds
        t=targets[x["target_id"]]
        assert (x["prompt"],x["reference_gap"],x["condition"],x["target_system"],x["composition"],x["reconstruction_seed"])==(
                t["prompt"],t["reference_gap"],{"formation_energy_per_atom":t["target"]},t["system"],t["composition"],t["reconstruction_seed"])
        f=("atom_symbols","candidate_id","composition","condition","draw_index","method","prompt","prompt_sha256",
           "reconstruction_seed","reference_gap","request_id","rng","sampling_seed","stage","tape_sha256","target_id","target_system")
        requests.append({k:x[k] for k in f}|{"training_seed":x["training_seed"]})
        assert x["record_id"] not in raw
        raw[x["record_id"]]=x
    q={(x["training_seed"],x["target_id"],x["draw_index"]) for x in requests}
    assert q==set(product(seeds,targets,range(8))) and len(q)==len(requests)
    assert len({x["request_id"] for x in requests})==len({x["tape_sha256"] for x in requests})==len(requests)

    pools=[q for q in read(old/"pools.json") if q["policy"]=="MLE"]
    chosen={(x["seed"],x["target"],x["method"]):x for x in read(old/"eight_group_selection.json") if x["model"]=="MLE"}
    check_n=0
    for p in pools:
        assert len(p["rows"])==8
        for y in p["rows"]:
            x=raw[y["id"]]
            assert (x["training_seed"],x["target_id"],x["draw_index"])==(p["seed"],p["target_id"],y["draw"])
        for method in ("D2","D4"):
            out,rr=take(p["rows"],p["distance"],method,3,p["seed"],p["target_id"])
            original=chosen[p["seed"],p["target_id"],method]
            assert out==original["selected_draws"]
            assert measure(p,out,8)["joint"]==original["joint"]
            assert sum(x["reason"]=="quality-fallback" for x in rr)==original["quality_fallback"]
            check_n+=1
    assert len(pools)*8==len(requests)
    save(M/f"{stage}_requests.json",requests)
    return dict(targets=len(targets),seeds=seeds,requests=len(requests),selection_blocks=check_n,
                request_path=f"manifests/{stage}_requests.json",request_sha=sha(M/f"{stage}_requests.json"))


def main():
    checklist(M/"prereg.sha256")
    files={}
    for b,rel in (
        (P111,["manifests/identity.json","manifests/C0_protocol.md","manifests/C0_result.json","src/select111.py",
               "src/metrics111.py","src/property111.py","src/reconstruct111.py","src/b2_prompt.py",
               "data/C0_confirmation/generation_receipt.json","reports/P111_GO_STOP_Decision.md"]),
        (P112,["manifests/combination_lock.json","reports/P112_D4_Combination_Results.md",
               "manifests/historical_sources.sha256","data/test/D4_decision.json","data/test/D4_anchor_diagnostic.csv","src/scheduling112.py"]),
        (P113,["manifests/experiment_lock.json","manifests/test_targets.json","manifests/pilot_targets.json",
               "manifests/delivery_verification.json","manifests/test_completed_lease.json","manifests/pilot_lease.json",
               "src/generate113.py"]+[
                 f"data/{s}/{name}" for s in ("pilot","test")
                 for name in ("generated.json","pools.json","generation_receipt.json","eight_group_selection.json",
                              "evaluation/work/endpoint_records.json","fingerprints.npz","metric_receipt.json",
                              "evaluation/work/geometry_receipt.json","evaluation/work/p0/receipt.json","evaluation/work/alignn/receipt.json")]),
        (P114,["reports/P114_GO_STOP_Decision.md","manifests/cif_verification.json","manifests/source_identities.json",
               "data/checkpoint_verification.csv"])):
        idx=digests(b)
        for r in rel:
            check(b/r,idx[r]);files[str(b/r)]=idx[r]
    old=read(P113/"manifests/experiment_lock.json")
    models=[m for m in old["models"] if m["method"]=="MLE"]
    assert len(models)==3 and {m["training_seed"] for m in models}==set(SEEDS)
    p114=[x for x in rows(P114/"data/checkpoint_verification.csv") if x["method"]=="MLE"]
    for m in models:
        check(Path(m["path"]),m["sha256"])
        assert any(m["sha256"]==r["sha256"] and int(r["training_seed"])==m["training_seed"] for r in p114)
        files[m["path"]]=m["sha256"]
    for path,expected in old["files"].items():
        check(Path(path),expected)
        files[path]=expected
    cfg=old["config"]
    assert cfg["frozen_policy"]==dict(width=20,window=415,temperature=.9,top_k=50,top_p=.9)
    for field,key in (("c2","c2_source_sha256"),("vocabulary","vocabulary_sha256")):
        f=(P108/cfg["files"][field]).resolve()
        check(f,cfg["service"][key])
        files[str(f)]=sha(f)
    panels={s:stage_admit(s,old) for s in ("pilot","test")}
    historic=read(P111/"data/C0_confirmation/generation_receipt.json")
    p111targets={x["target_id"] for x in read(P111/"manifests/test_targets.json")}
    overlap=len(p111targets & {x["target_id"] for x in read(P113/"manifests/test_targets.json")})
    assert overlap==104 and historic["checkpoint_sha256"] not in {x["sha256"] for x in models}
    save(M/"experiment_lock.json",dict(status="PASS",models=models,panels=panels,config=cfg,files=files,K=8,R=3,
             p111_c0_observed_rows=historic["requests"],p111_c0_checkpoint=historic["checkpoint_sha256"],
             p111_c0_eligible_for_reuse=False,test_conditions_previously_used=overlap,
             new_gpu_caps=dict(pilot_seconds=240,total_seconds=900)))
    print("P113 MLE admissions",panels,"history C0 not matched",flush=True)


if __name__=="__main__":
    main()
