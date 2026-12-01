"""Cross-check final commits and name every deliverable in a SHA-256 manifest."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from prep import ARMS, ROOT, SEEDS, read, sha, verify

REQUIRED=("protocol","historical_PRA_attribution","architecture_and_causality_validation","training_results","generation_results",
          "equal_budget_results","long_range_reference_analysis","structure_property_tradeoff",
          "factorial_interaction_analysis","second_innovation_recommendation","final_decision")


def audits():
    detail={}
    global_ids={}
    for seed in SEEDS:
        run=ROOT/"runs"/str(seed)
        verify(run/"manifests/freeze.sha256",run)
        for phase in ("dev","test","budget"):
            verify(run/"manifests"/f"{phase}_freeze.sha256",run)
            rs=read(run/"manifests"/f"{phase}_requests.json")
            ids={r["request_id"] for r in rs}
            assert len(ids)==len(rs) and not ids.intersection(global_ids)
            global_ids.update(dict.fromkeys(ids,(seed,phase)))
        arms=read(run/"manifests/test_owners.json")
        assert set(arms)==set(ARMS)
        fits={}
        for a,name in arms.items():
            v=read(run/"training"/a/"done.json")
            panel=read(run/"test/generation"/name/"done.json")
            assert v["total_updates"]==2000==v["step"]
            assert panel["count"]==500
            sel=read(run/"manifests/selection.json")["choices"][a]
            cfg=read(run/"test/configs/cases.json")[name]
            assert cfg["sha256"]==sel["sha256"]==panel["weight_sha"]==sha(Path(cfg["path"]))
            assert a==cfg["method"] or cfg["method"]=="Frozen" and sel["selected"]["step"]==0
            data=run/"test/generation"/name
            assert len(list(data.glob("block_*.json")))==25
            assert all(int(k["physical_steps"])==415 for k in panel["times"])
            rec=run/"test/reconstruction/results"/name
            vals=list(rec.glob("*.json"))
            assert len(vals)==500
            for ep in vals:
                z=read(ep)
                if z["reasonable"]:
                    assert z["evidence_dir"] and z.get("structure_json")
                    assert (Path(z["evidence_dir"])/z["structure_json"]).is_file()
            fits[a]=dict(requests=500,selected=cfg["step"],sha=cfg["sha256"],case=name,training=v["trace_sha256"])
        detail[str(seed)]=fits
    legacy=read(ROOT/"manifests/upstream_sha.json")
    assert all(sha(Path(k))==v for k,v in legacy.items())
    ledger=read(ROOT/"logs/gpu_budget.json")
    assert {x["card"] for x in ledger}=={0,6} and all(x["status"] is not None for x in ledger)
    assert (used:=sum(x["wall_s"] for x in ledger)/3600)<=6
    note=dict(formal_logical=sum(v["requests"] for m in detail.values() for v in m.values()),fits=detail,
              gpu_hours=used,leases=len(ledger),gpu_failure_count=sum(x["status"]!=0 for x in ledger),old_hashes_verified=len(legacy))
    assert note["formal_logical"]==6000
    (ROOT/"manifests/verification.json").write_text(json.dumps(note,indent=2)+"\n")
    print("VERIFIED",note["formal_logical"],used,note["old_hashes_verified"],flush=True)


def seal():
    for report in REQUIRED:
        assert (ROOT/"reports"/f"P93_{report}.md").is_file()
    assert (ROOT/"reports/P93_experiment_summary.csv").is_file()
    assert (ROOT/"README.md").is_file()
    buckets=["configs","logs","manifests","reports","runs","sources","src"]
    files=[ROOT/"README.md", *(p for k in buckets for p in (ROOT/k).rglob("*") if p.is_file()
        and not str(p).endswith((".partial",".tmp",".lock")) and "__pycache__" not in p.parts)]
    choices=sorted(set(files),key=lambda p:str(p.relative_to(ROOT)))
    with ThreadPoolExecutor(max_workers=12) as workers:
        arr=workers.map(sha,choices)
        destination=ROOT/"SHA256SUMS"
        temp=destination.with_suffix(".partial")
        with temp.open("w") as handle:
            for digest,path in zip(arr,choices,strict=True):
                handle.write(f"{digest}  {path.relative_to(ROOT)}\n")
        temp.replace(destination)
    print("SEALED",len(choices),"SHA256 entries",sha(destination),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audits()
    elif sys.argv[1]=="seal":
        seal()
    else:
        raise ValueError(sys.argv[1])
