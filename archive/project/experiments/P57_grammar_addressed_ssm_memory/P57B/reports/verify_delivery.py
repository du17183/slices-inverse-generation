"""Verify frozen parent identities, output coverage and resource release."""
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parents[1]
D=HERE/"data"
R=HERE/"runs"
ARMS=("A0","A1","A2","A3","A4","W3")


def read(p):
    return json.loads(p.read_text())


def check(where,name):
    subprocess.run(["sha256sum","--check","--quiet",name],cwd=where,check=True)


def main():
    check(HERE.parent,"SHA256SUMS")
    check(HERE.parent.parent/"P56_innovation_discovery","SHA256SUMS")
    check(HERE,"manifests/design.sha256")
    check(HERE,"manifests/launch.sha256")
    check(HERE,"manifests/timing.sha256")
    docs=re.findall(r"^\d+\. `(reports/P57B_[\w.]+)`",(HERE/"protocol.md").read_text(),re.M)
    assert len(docs)==19 and all((HERE/k).is_file() for k in docs)
    cfg=read(HERE/"config/locked.json")
    pre=read(HERE/"manifests/frozen.json")
    assert len({json.dumps(x,sort_keys=True) for x in pre["init_hashes"].values()})==1
    assert read(D/"cpu_qa.json")["status"]=="PASS"
    req=read(D/"requests.json")
    assert len(req)==cfg["generation_count"]
    ids=[r["request_id"] for r in req]
    assert len(set(ids))==len(ids)==500
    observed={}
    global_ids=set()
    for arm in ARMS:
        for dec in ("C0","C2"):
            loc=R/arm/dec
            raw=loc/"raw.json"
            final=loc/"outcomes.json"
            for p in (raw,final):
                if not p.exists():
                    continue
                rows=read(p)
                assert [x["request_id"] for x in rows]==ids
                assert len({x["sample_id"] for x in rows})==500
                if p==final:
                    this={x["sample_id"] for x in rows}
                    assert not this&global_ids
                    global_ids|=this
            if raw.exists():
                observed[f"{arm}:{dec}"]=dict(raw=len(read(raw)),final=len(read(final)) if final.exists() else 0)
    train={}
    for arm in ("A1","A2","A3"):
        loc=R/arm
        p=loc/"receipt.json"
        if p.exists():
            row=read(p)
            assert row["seed"]==42 and row["counts"]["input_tokens"]==9266069
            assert row["counts"]["future_labels"]==9202069
            assert all((loc/f"step_{i}"/"identities.json").is_file() for i in (0,500,1000,1500,2000))
            train[arm]={"updates":2000,"active_match":row["active_match"]}
    resources=read(HERE/"logs/gpu_invocation.json")
    assert resources["physical"] in (0,5) and resources["gpu_hours"]<=.75
    extra=HERE/"logs/timing_invocation.json"
    timing=read(extra) if extra.exists() else None
    if timing:
        assert timing["physical"]==resources["physical"] and timing["uuid"]==resources["uuid"]
    assert resources["gpu_hours"]+(timing or {}).get("gpu_hours",0)<=.75
    result=read(D/"analysis.json")
    if resources["exit_code"]==0:
        assert len(train)==3
        assert len(observed)==12 and len(global_ids)==6000
        assert result["decision"]["status"] in ("GO","STOP")
    if (HERE/"logs/gpu_guard.jsonl").exists():
        processes={str(json.loads(x)["pid"]) for x in (HERE/"logs/gpu_guard.jsonl").read_text().splitlines()}
        ended=(HERE/"logs/processes_end.csv").read_text().splitlines()[1:]
        assert not processes&{x.split(",")[1].strip() for x in ended}
        if timing:
            ended=(HERE/"logs/processes_timing_end.csv").read_text().splitlines()[1:]
            assert not processes&{x.split(",")[1].strip() for x in ended}
    print(json.dumps(dict(status="PASS",report_count=len(docs),documented_gpu=resources,supplement_timing=timing,
        intact=True,all_requests=len(ids),training=train,observed=observed,full_results=len(global_ids),
        scientific_decision=result["decision"]),indent=2))


if __name__=="__main__":
    main()
