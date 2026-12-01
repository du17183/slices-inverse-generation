"""Verify the actual pilot archives and original input contract."""
import subprocess

from study49 import DATA,HERE,ROOT,PLAN,RUNS,active_arms,data,dump,sha,weight


def main():
    subprocess.run(["sha256sum","--quiet","-c","config/execution.sha256"],cwd=HERE,check=True)
    identity=data(DATA/"identity_lock.json")
    for a,r in identity["reused"].items():
        assert sha(ROOT/r["path"])==r["sha256"],a
    for p,expected in identity["p26_sha"].items():
        assert sha(ROOT/p)==expected
    b=data(DATA/"measured_budget.json")
    n=b["requests"]
    requests=data(DATA/"requests.json")[:n]
    gpu=data(DATA/"gpu_receipt.json")
    assert gpu["status"]=="PASS" and gpu["held_s"]<=b["actual_bound_s"]<=PLAN["planning_ceiling_s"]
    assert data(DATA/"cpu_receipt.json")["status"]=="PASS"
    for a in ("M3","M4"):
        r=data(RUNS/a/"receipt.json")
        assert r["counts"]["input_tokens"]==9266069 and r["counts"]["future_labels"]==9202069
        assert r["updates"]==2000 and r["params"]==data(DATA/"causal_contract.json")["arms"][a]["parameters"]
        for idfile in (RUNS/a).glob("step_*/identities.json"):
            for name in ("model","optimizer"):
                assert sha(idfile.parent/f"{name}.pt")==data(idfile)[f"{name}_sha"]
    count=0
    for a in active_arms():
        _,d,w=weight(a)
        for dec in ("C0","C2"):
            p=RUNS/"pilot"/a/dec
            timings=data(p/"decode_timing.json")
            assert timings["weight_sha"]==d and timings["model_step"]==w and not timings["future_heads_called"]
            rows=data(p/"outcomes.json")
            for r,s in zip(rows,requests,strict=True):
                assert len(r["token_ids"])==415 and r["weight_sha"]==d
                assert (r["request_id"],r["rng_seed"],r["condition"],r["target_system"])==(
                    s["request_id"],s["rng"],s["condition"],s["target_system"])
                if r.get("structure_json"):
                    file=p/"reconstruction"/r["structure_json"]
                    assert file.is_file() and file.with_suffix(".cif").is_file()
            count+=len(rows)
    assert len(list((HERE/"reports").glob("P49_*.md")))>=13
    dump(DATA/"verification.json",dict(status="PASS",requests=count,arms=active_arms(),held_s=gpu["held_s"],
         decision=data(DATA/"decision.json")["status"]))


if __name__=="__main__":
    main()
