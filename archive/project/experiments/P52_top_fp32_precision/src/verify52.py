"""Final completeness, frozen thresholds, artifact identities and resource checks."""
import csv
import json

from common52 import DATA, DESIGN, HERE, REPORT, RUNS, digest, dump, load

def main():
    identity=load(DATA/"frozen_inputs.json")
    assert digest(REPORT/"P52_preregistered_analysis.md")==identity["preregistered"]
    assert digest(HERE/"config/design.json")==identity["plan"]
    assert all(digest(DATA/f"requests_{s}.json")==h for s,h in identity["requests"].items())
    timings=[json.loads(r) for r in (DATA/"gpu_ledger.jsonl").read_text().splitlines()]
    card_seconds=sum(r["held_s"] for r in timings)
    assert card_seconds<=DESIGN["budget_gpu_seconds"]
    for r in timings:
        assert r["prelaunch"]["uuid"]==r["final"]["uuid"]==DESIGN["uuid"][str(r["index"])]
        assert str(r["pid"]) not in {p[0] for p in r["final"]["apps"]}
    run_files=[]
    for seed in DESIGN["seeds"]:
        for arm in ("T0","T1"):
            loc=RUNS/"train"/str(seed)/arm
            if not (loc/"receipt.json").exists():
                continue
            receipt=load(loc/"receipt.json")
            assert receipt["updates"]==2000
            assert sorted(map(int,receipt["curve"]))==[0,500,1000,1500,2000]
            assert receipt["counts"]["input_tokens"]==receipt["counts"]["aux_positions"]==identity["schedules"][str(seed)]["tokens"]
            for step in receipt["curve"]:
                vault=loc/f"step_{step}"
                idn=load(vault/"identities.json")
                assert (vault/"model.pt").stat().st_size>0
                if int(step):
                    assert (vault/"optimizer.pt").stat().st_size>0
                run_files.append(dict(seed=seed,arm=arm,step=int(step),directory=str(vault.relative_to(HERE)),**idn))
    actual=0
    raw_requests=0
    for seed in DESIGN["seeds"]:
        roster=load(DATA/f"requests_{seed}.json")
        for arm in DESIGN["arms"]:
            for d in ("C0","C2"):
                p=RUNS/"generation"/str(seed)/arm/d
                raw=p/"raw.json"
                if raw.exists():
                    values=load(raw)
                    assert [r["request_id"] for r in values]==[r["request_id"] for r in roster]
                    raw_requests+=len(values)
                if not (p/"cpu_complete.json").exists():
                    continue
                out=p/"outcomes.json"
                assert digest(out)==load(p/"cpu_complete.json")["outcomes_sha"]
                r=load(out)
                assert [a["request_id"] for a in r]==[a["request_id"] for a in roster]
                assert len(r)==500 and len({a["sample_id"] for a in r})==500
                assert (p/"matching.json").is_file() and (p/"distances.npz").is_file()
                actual+=1
    expected=set()
    protocol=(DATA/"protocol.md").read_text()
    for line in protocol.splitlines():
        if line.lstrip().startswith(tuple(str(i)+". `reports/" for i in range(1,15))):
            expected.add(line.split("`")[1])
    assert len(expected)==14
    missing=[name for name in sorted(expected) if not (HERE/name).is_file()]
    summary=REPORT/"P52_experiment_summary.csv"
    if summary.is_file():
        with summary.open() as f:
            assert len(list(csv.DictReader(f)))==actual
    dump(DATA/"final_verification.json",dict(status="PASS" if not missing and actual==36 and len(run_files)==30 else "PARTIAL",
       checkpoints=run_files,covered_cells=actual,raw_requests=raw_requests,verified_reports=len(expected)-len(missing),
       report_missing=missing,gpu_seconds=card_seconds,gpu_hours=card_seconds/3600,gpu_jobs=len(timings)))

if __name__=="__main__":
    main()
