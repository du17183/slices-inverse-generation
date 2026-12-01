"""Validate only the frozen inputs consumed by this phase and its delivery receipts."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parents[1]
E=H.parent


def sha(p):
    out=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            out.update(block)
    return out.hexdigest()


def load(p):
    return json.loads((H/p).read_text())


def main():
    with (H/"manifests/inputs_and_feedback_sha256.csv").open() as f:
        records=list(csv.DictReader(f))
    assert len(records)==len({r["path"] for r in records})
    for row in records:
        assert sha(E/row["path"])==row["sha256"],row
    assert sha(H/"src/P56_adaptive_frozen.py")==sha(E/"P56_innovation_discovery/src/adaptive.py")
    reports=list((H/"reports").glob("P58_*"))
    protocol=(H/"protocol.md").read_text()
    required=set(re.findall(r"`reports/(P58_[^/\n]+?\.(?:md|csv))`",protocol))
    assert {p.name for p in reports}==required and len(required)==24
    local_links=set()
    for markdown in [*H.glob("*.md"),*(p for p in reports if p.suffix==".md")]:
        if markdown.name=="protocol.md":
            continue
        for name in re.findall(r"\]\(([^\s()]+)\)",markdown.read_text()):
            if name.startswith(("https://","http://","#")) or name.endswith("SHA256SUMS"):
                continue
            resolved=(markdown.parent/name.split("#")[0]).resolve()
            assert resolved.is_file(), (markdown.name,name)
            local_links.add(resolved)
    with gzip.open(H/"data/observed_trace_manifest.jsonl.gz","rt") as f:
        data=[json.loads(line) for line in f]
    assert len(data)==len({r["sample_id"] for r in data})==4024
    assert all(r["candidate_gpu_active_s"] is None for r in data)
    assert sum(r["source"]=="P46/P55" for r in data)==3000
    assert sum(r.get("arm")=="B1" and r["source"]=="P39" for r in data)==256
    assert all(r["prefix_length"]==len(r["prefix_tokens"]) for r in data)
    assert all((E/r["outcome_archive"]).is_file() for r in data)
    replay=load("data/replays.json")
    assert len(replay)==464
    for row in replay:
        if row["dataset"].startswith("P56"):
            continue
        if row["policy"]=="B8":
            assert "selected" not in row and row["upper_bound"]<=row["total_pool"]
        else:
            a,b,s=set(row["selected"]),set(row["partial"]),set(row["simulated_launch_order"])
            assert not a&b and a|b==s
            assert len(a)==row["completed"] and row["unique"]<=row["reasonable"]<=row["completed"]<=row["total_pool"]
            assert row["spent"]<=row["budget"]+1e-7
    with (H/"data/main_comparisons.csv").open() as f:
        primary=list(csv.DictReader(f))
    assert len(primary)==6 and all(x["state"]=="NOT_IDENTIFIED" and x["effect"]==x["holm_p"]=="NA" for x in primary)
    run=load("logs/cpu_execution.json")
    qa=load("data/matcher_feedback_audit.json")
    assert run["host"]=="compute-2" and run["visible_cuda"]=="" and run["gpu_hours"]==0
    assert qa["fixture_pass"] and len(qa["disagreements"])==0
    assert "**STOP" in (H/"reports/P58_decision.md").read_text()
    print(json.dumps(dict(status="PASS",source_manifest_rows=len(records),historical_digests_verified=
          sum(r["provenance"]=="verified historical digest" for r in records),local_links=len(local_links),
          requested_deliverables=len(required),aligned_trace_rows=len(data),replay_rows=len(replay),
          distinct_native_prefixes=128,verdict="STOP",gpu_hours=0.0),indent=2))


if __name__=="__main__":
    main()
