"""Check the closed P57-A evidence before sealing the deliverables."""
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parents[1]
B = HERE / "benchmarks"


def load(path):
    return json.loads(path.read_text())


def main():
    p56 = HERE.parent / "P56_innovation_discovery"
    subprocess.run(["sha256sum","--check","--quiet","SHA256SUMS"],cwd=p56,check=True)
    for name in ("analysis_lock.sha256","cpu_input_lock.sha256","supplement_lock.sha256"):
        subprocess.run(["sha256sum","--check","--quiet",f"manifests/{name}"],cwd=HERE,check=True)
    for path in sorted(B.glob("attempt_*/SHA256SUMS")):
        subprocess.run(["sha256sum","--check","--quiet",path.name],cwd=path.parent,check=True)
    docs=re.findall(r"^\d+\. `(reports/P57[AB][\w.]+)`",(HERE/"protocol.md").read_text(),re.M)
    assert len(docs)==21 and len(set(docs))==21
    assert all((HERE/name).is_file() and (HERE/name).stat().st_size>0 for name in docs)
    missing=[]
    for path in [HERE/"README.md",*sorted((HERE/"reports").glob("*.md"))]:
        for m in re.findall(r"\]\(([^\s()]+)\)",path.read_text()):
            parts=urlsplit(m)
            if not parts.scheme and not parts.netloc and parts.path:
                cand=path.parent/unquote(parts.path)
                if not cand.exists() and cand!=HERE/"SHA256SUMS":
                    missing.append((str(path),m))
    assert not missing,missing
    cpu=load(HERE/"data/cpu_tests.json")
    gpu=load(B/"correctness.json")
    perf=load(B/"performance_gate.json")
    supp=load(B/"supplemental/completion.json")
    assert cpu["status"]==gpu["status"]==perf["status"]==supp["status"]=="PASS"
    assert not cpu["cuda_initialized"]
    receipt_locations=[*sorted(B.glob("attempt_*/launch_receipt.json")),B/"launch_receipt.json",B/"supplemental/launch_receipt.json"]
    clocks=[load(p) for p in receipt_locations]
    assert [c["exit_code"] for c in clocks]==[1,1,0,0]
    assert len({(r["uuid"],r["physical"]) for r in clocks})==1
    hours=sum(r["counted_gpu_hours"] for r in clocks)
    assert hours<1.0
    before_after_details=[]
    for path in receipt_locations:
        before=path.parent/"processes_before.csv"
        after=path.parent/"processes_after.csv"
        same=sorted(before.read_text().splitlines())==sorted(after.read_text().splitlines())
        assert same
        before_after_details.append({"path":str(path.parent.relative_to(HERE)),"same_process_table":same})
    timings=[r for p in (B/"steady_timings.jsonl",B/"supplemental/steady_timings.jsonl")
             for r in map(json.loads,p.read_text().splitlines())]
    assert len(timings)==30
    assert all(x["repeats"]==30 and all(len(y["wall_ms"])==30 and len(y["warmup_wall_ms"])==5
               for y in x["result"].values()) for x in timings)
    result=dict(status="PASS",reports=len(docs),CPU_test_groups=len(cpu["tests"]),GPU_test_groups=len(gpu["tests"]),
        benchmark_groups=len(timings),gpu_invocations=len(clocks),gpu_h=hours,device_release=before_after_details,
        approved_gpu_cap=1.0,archives_rechecked=True)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
