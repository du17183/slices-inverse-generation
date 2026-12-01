"""Verify the per-request evidence and immutable manifests after the studies stop."""
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    return json.loads(name.read_text())


def lines(name):
    return [json.loads(x) for x in name.read_text().splitlines()]


def verify():
    cfg=load(ROOT/"configs/development.json")
    for m in ("v4_source","inputs","bandgap_weight","development_execution"):
        subprocess.run(["sha256sum","-c","--quiet",f"configs/{m}.sha256"],cwd=ROOT,check=True)
    repositories=[]
    for name in ("SLICES","MatterGPT","MatGPT","SLICES-PLUS"):
        repo=ROOT/"repositories"/name
        meta=lambda *args: subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
        assert not meta("status","--porcelain")
        receipt=f"logs/remote/checkout_{name}.txt"
        checkout=datetime.fromtimestamp((ROOT/receipt).stat().st_mtime).astimezone().isoformat()
        repositories.append(dict(name=name,commit=meta("rev-parse","HEAD"),url=meta("remote","get-url","origin"),
            tag=meta("tag","--points-at","HEAD"),checkout_time=checkout,checkout_receipt=receipt))
    with (ROOT/"reports/source_versions.csv").open("x") as f:
        w=csv.DictWriter(f,list(repositories[0]));w.writeheader();w.writerows(repositories)
    summary=load(ROOT/"reports/result_digest.json")
    group=load(ROOT/"data/metadata/dataset_audit.json")
    assert group["sampled_100"] and len(group["sampled_100"])==100 and group["equivalent_group_cross_pairs"]==0
    checked=[]
    for r in summary["studies"]:
        k=f"baseline_{r['objective']}_seed{r['seed']}"
        scope=ROOT/"experiments"/k
        log=ROOT/"logs"/k
        if r["status"]!="PASS":
            checked.append(dict(run=k,status=r["status"]))
            continue
        c=load(scope/"config.yaml")
        vocab=load(scope/"vocab.json")["stoi"]
        m=load(scope/"metrics.json")
        assert c["causal_prefix_max_difference"]==0 and c["params"]["num_props"]==len(cfg["objectives"][r["objective"]]["labels"])
        assert len(vocab)==183 and c["params"]["block_size"]==415 and len(set(vocab.values()))==183
        assert m["test"]["all_n"]==238*415 and r["physical_gpu"] in (3,4)
        assert 1<=r["best_epoch"]<=r["epochs"]<=20
        with (log/"gpu_before.csv").open() as f:
            device=list(csv.reader(f))[1]
        assert device[0]==str(r["physical_gpu"]) and device[1].strip().removeprefix("GPU-")==r["gpu_uuid"]
        assert (scope/"baseline.pt").stat().st_size>50_000_000
        raw=lines(scope/"samples.jsonl")
        assert len(raw)==r["requests"]==cfg["sampling"]["count"]
        eval_dir=scope/"evaluation"
        evaluations=load(eval_dir/"outcomes.json")
        assert len(evaluations)==len(raw)==len(lines(eval_dir/"raw_reconstruction.jsonl"))
        values=cfg["objectives"][r["objective"]]
        for i,(x,y) in enumerate(zip(raw,evaluations)):
            assert x["candidate_id"]==y["candidate_id"]==i
            assert x["token_ids"]==y["token_ids"] and len(x["token_ids"])==415
            assert set(x["token_ids"])<=set(vocab.values())
            assert x["condition"]==dict(zip(values["labels"],values["target"]))
            if y["reasonable"]:
                assert y["full_reconstruction"] and (eval_dir/y["structure_json"]).is_file()
        for prop in ("formation_energy_per_atom","band_gap"):
            estimator=lines(eval_dir/f"proxy_{prop}.jsonl")
            assert [t["id"] for t in estimator]==list(range(len(raw)))
        weight_hash=subprocess.check_output(["sha256sum",str(scope/"baseline.pt")],text=True).split()[0]
        provenance=dict(source_commit="94ef8e079b69c37138159805e3c701b8df87a5d7",
                        training_seed=r["seed"],objective=r["objective"],weight_sha256=weight_hash,
                        split_manifest_sha256=c["split_sha256"],gpu_physical_index=r["physical_gpu"],gpu_uuid=r["gpu_uuid"],
                        process_start_CST=r["start_CST"],process_end_CST=r["end_CST"],
                        source_lock="configs/v4_source.sha256",execution_lock="configs/development_execution.sha256")
        with (scope/"provenance.json").open("x") as f:
            json.dump(provenance,f,indent=2)
        checked.append(dict(run=k,status="PASS",all_raw=len(raw),
                            output_status=dict(Counter(t["status"] for t in evaluations)),vocab=len(vocab),checkpoint_bytes=(scope/"baseline.pt").stat().st_size))
    result=dict(repositories_clean=True,input_manifests="PASS",
                per_run=checked,raw_request_count=sum(x.get("all_raw",0) for x in checked),
                formal_validated=sum(x["status"]=="PASS" for x in checked))
    with (ROOT/"reports/integrity_receipt.json").open("x") as f:
        json.dump(result,f,indent=2)
    print(result["formal_validated"],result["raw_request_count"],"PASS")


if __name__=="__main__":
    verify()
