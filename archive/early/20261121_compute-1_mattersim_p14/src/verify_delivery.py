"""Validate all archived source, state, and required P14 result identities."""
import csv
import json
from pathlib import Path
import subprocess

from structure_metrics import ROOT, load, sha, write_json

ARMS={"1m":"mattersim_1m","5m":"mattersim_5m","nequip_s":"nequip"}


def check_manifests(root, manifest):
    a=subprocess.run(["sha256sum","-c",str(manifest)],cwd=root,capture_output=True,text=True)
    if a.returncode:
        raise RuntimeError(a.stdout+a.stderr)
    return sum(line.endswith(": OK") for line in a.stdout.splitlines())


def main():
    p=ROOT/"audit"
    upstream={name:check_manifests(ROOT.parent/name,"FILES_SHA256SUMS") for name in (
      "20261121_compute-1_mattergpt_p10","20261121_compute-1_mattergpt_p11","20261121_compute-1_mattersim_p13")}
    phase_locks={name:check_manifests(ROOT,"audit/"+name) for name in (
      "panel_lock.sha256","formal_source_lock.sha256","alignn_source_lock.sha256","sampling_code.sha256","batch_entry_lock.sha256")}
    model_lock=load(p/"model_lock.json")
    model={k:sha(v["path"]) for k,v in model_lock.items() if isinstance(v,dict)}
    if any(d!=model_lock[k]["sha256"] for k,d in model.items()):
        raise ValueError("Model digest mismatch")
    panel=load(ROOT/"sampling/manifest.json")
    assert len(panel)==len({r["cif_sha256"] for r in panel})==len({r["structure_id"] for r in panel})==64
    with (p/"historical_endpoint_manifest.csv").open() as f:
        history=list(csv.DictReader(f))
    cache={}
    for r in history:
        if r["cif"] not in cache:
            cache[r["cif"]]=sha(r["cif"])
        if cache[r["cif"]]!=r["cif_sha256"]:
            raise ValueError(f"Historical CIF altered: {r['request_id']}")
    assert len(history)==3832
    counts={}
    for name,folder in ARMS.items():
        counts[name]={"single_records":0,"single_pass":0,"fixed_records":0,"cell_records":0,"trajectory_logs":0,
                      "failure_or_skip_records":0,"hard_arrays":0}
        for r in panel:
            k=r["structure_id"]
            raw=r["cif_sha256"]; state=r["state_sha256"]
            assert sha(ROOT/"structures/original"/k/"input.cif")==raw
            d=ROOT/"single_point"/folder/k
            assert sha(d/"input.cif")==raw
            sp=load(d/"result.json")
            assert sp["input_sha256"]==raw
            counts[name]["single_records"]+=1
            if sp["status"]=="PASS":
                assert sp["state_sha256"]==state
                counts[name]["single_pass"]+=1
            for stage in ("fixed","cell"):
                d=ROOT/"relaxation"/folder/k/stage
                out=load(d/"result.json")
                assert (out["input_sha256"],out["state_sha256"])==(raw,state)
                counts[name][stage+"_records"]+=1
                if out["status"].startswith("CONVERGED"):
                    assert (d/"after.cif").is_file() and (d/"after.json").is_file()
                    assert out["steps"]<=150 and out["final"]["max_force_eV_A"]<=.02
                    if stage=="cell":
                        assert out["final"]["max_abs_stress_GPa"]<=.5
                else:
                    assert out["reason"]
                    counts[name]["failure_or_skip_records"]+=1
                if out.get("hard_codes"):
                    assert (d/"guard.json").is_file() and (d/"guard_state.npz").is_file()
                    counts[name]["hard_arrays"]+=1
                if (d/"steps.jsonl").is_file():
                    with (d/"steps.jsonl").open() as f:
                        count=sum(1 for _ in f)
                    assert count==out["efs_count"] and (count or out["status"] in ("FAIL","GEOMETRY_GUARD"))
                    counts[name]["trajectory_logs"]+=1
                if out.get("final"):
                    assert (d/"after.json").is_file()
        for control in ("Si","NaCl","BaS"):
            q=load(p/"PBE_controls"/name/f"{control}.json")
            assert q["state_sha256"]==q["pbe"]["state_sha256"]
    with (ROOT/"bandgap/alignn_predictions.csv").open() as f:
        b=list(csv.DictReader(f))
    assert len(b)==len({(r["structure_id"],r["geometry"]) for r in b})==192
    for r in b:
        if r["status"]=="PASS":
            assert sha(ROOT/r["source"])==r["source_sha256"]
    expected={"geometry/geometry_metrics.csv":576,"geometry/anomaly_records.csv":384,
              "geometry/structure_matching.csv":384,"disagreement/model_disagreement.csv":192}
    for name,n in expected.items():
        with (ROOT/name).open() as f:
            actual=sum(1 for _ in csv.DictReader(f))
        if actual!=n:
            raise ValueError(f"{name}: {actual} instead of {n}")
    batch={}
    for arm in ("1m","5m"):
        for size in (1,4,8,16):
            d=load(ROOT/f"performance/batch/{arm}/batch{size}.json")
            if d["status"]=="PASS":
                assert len(d["results"])==3 and all(len(r["values"])==64 and r["ev_ok"] for r in d["results"])
            batch[f"{arm}_batch{size}"]=d["status"]
    result=dict(upstream_files_verified=upstream,phase_locks=phase_locks,weight_digests=model,
                historical_request_cifs_verified=len(history),historical_distinct_paths=len(cache),
                exact_panel_count=len(panel),outputs=counts,alignn_rows=len(b),pbe_same_state_pairs=9,
                native_batch_status=batch)
    write_json(p/"hash_verification.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
