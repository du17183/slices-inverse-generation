"""Confirm that final P48 decisions and on-disk identities agree with the contracted execution."""
import json
import subprocess

from study48 import DATA, HERE, P47, PLAN, RUNS, WEIGHTS, checkpoint, data, dump, sha


def main():
    for manifest in ("launch","stage_c"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{manifest}.sha256"],cwd=HERE,check=True)
    history=data(DATA/"historical_audit.json")
    for tag,expected in history["input_sha256"].items():
        for file,h in expected.items():
            assert sha(P47/"runs"/tag/file)==h,(tag,file)
    end=data(DATA/"decision.json")
    select=data(DATA/"algorithm_selection.json")
    records=[data(DATA/f"gpu_{name}.json") for name in ("B","C","pilot") if (DATA/f"gpu_{name}.json").is_file()]
    assert all(r["status"]=="PASS" for r in records) and sum(r["held_s"] for r in records)<=PLAN["gpu_cap_s"]
    audit={}
    for c,arms,size in (("dev",list(WEIGHTS),PLAN["dev_count"]),
                        ("pilot",select["arms"] if select["algorithm"] else [],data(DATA/"smoke_budget.json")["pilot_count"])):
        if not arms:
            continue
        count=0
        roster=data(DATA/f"requests_{c}.json")[:size]
        for a in arms:
            _,digest,step=checkpoint(a)
            for dec in ("C0","C2"):
                f=RUNS/c/a/dec
                timing=data(f/"decode_timing.json")
                assert timing["weight_sha"]==digest and timing["model_step"]==step and not timing["future_heads_called"]
                rows=data(f/"outcomes.json")
                for r,ref in zip(rows,roster,strict=True):
                    assert (r["request_id"],r["rng_seed"],r["condition"],r["target_system"]) == (
                            ref["request_id"],ref["rng"],ref["condition"],ref["target_system"])
                    assert len(r["token_ids"])==415 and r["weight_sha"]==digest
                    if r.get("structure_json"):
                        path=f/"reconstruction"/r["structure_json"]
                        assert path.is_file() and path.with_suffix(".cif").is_file()
                count+=len(rows)
        audit[c]=count
    for a in ("W1","W3",*select["new_training"]):
        receipt=data(RUNS/a/"receipt.json")
        assert receipt["updates"]==2000 and receipt["counts"]["input_tokens"]==9266069
        assert receipt["counts"]["future_labels"]==9202069
        if a in ("W1","W3"):
            trace=[json.loads(line) for line in (RUNS/a/"updates.jsonl").read_text().splitlines()]
            assert len(trace)==2000 and {r["lambda2"] for r in trace}=={WEIGHTS[a]}
        for f in (RUNS/a).glob("step_*/identities.json"):
            for obj in ("model","optimizer"):
                assert sha(f.parent/f"{obj}.pt")==data(f)[f"{obj}_sha"]
    assert len(list((HERE/"reports").glob("P48_*.md")))==16
    assert (HERE/"reports/P48_experiment_summary.csv").is_file()
    assert audit["dev"]==end["n_development"]
    assert audit.get("pilot",0)==end["n_pilot"]
    dump(DATA/"verification.json",dict(status="PASS",validated_requests=audit,decision=end["status"],
          frozen_inputs=len(history["input_sha256"]),gpu_hours=end["gpu_h"],historical_files="unchanged sha256"))


if __name__ == "__main__":
    main()
