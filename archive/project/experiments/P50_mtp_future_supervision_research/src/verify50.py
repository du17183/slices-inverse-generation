"""Verify artifact completeness, paired identities, and held-card limits before sealing."""
from collections import Counter

from study50 import DATA, HERE, PLAN, RUNS, data, dump, sha, weight


def verify():
    common=data(DATA/"common_budget.json")["requests"]
    pairs=data(DATA/"requests.json")[:common]
    seen=set()
    totals=Counter()
    for stage in ("TOP","MuToR","LightMTP"):
        result=data(DATA/f"{stage}_generation_results.json")
        assert (HERE/stage/"reports"/f"P50_{stage}_pilot.md").is_file()
        assert result["n_per_arm_decode"]==common
        candidates=set(data(DATA/f"{stage}_arms.json"))
        for cell in result["cells"]:
            a,d=cell["arm"],cell["decode"]
            if (a,d) in seen:
                continue
            assert a in candidates
            seen.add((a,d))
            loc=RUNS/"pilot"/a/d
            raw=data(loc/"raw.json")
            outcomes=data(loc/"outcomes.json")
            t=data(loc/"decode_timing.json")
            wp,h,step=weight(a)
            assert sha(wp)==h
            assert len(raw)==len(outcomes)==t["requests"]==cell["requests"]==common
            assert t["weight_sha"]==h and not t["future_heads_called"] and t["model_step"]==step
            for req,r,out in zip(pairs,raw,outcomes,strict=True):
                assert r["token_ids"]==out["token_ids"] and len(r["token_ids"])==415
                assert (r["candidate_id"],r["request_id"],r["rng_seed"],r["condition"],r["target_system"])==(
                    req["candidate_id"],req["request_id"],req["rng"],req["condition"],req["target_system"])
                assert out["sample_id"]==r["sample_id"]
                assert r["weight_sha"]==out["weight_sha"]==h
            totals[stage]+=common
    resources=[data(p) for p in DATA.glob("*_gpu_receipt.json")]
    resources.extend(data(p) for p in HERE.glob("*/attempt_*/*_gpu_receipt.json"))
    limits=Counter()
    for r in resources:
        assert r["host"]=="compute-2" and r["index"]==0
        limits[r["stage"]]+=r["held_s"]
    assert sum(limits.values())<=PLAN["campaign_ceiling_s"]
    assert all(sec<=PLAN["planning_ceiling_s"] for sec in limits.values())
    init=data(DATA/"identity_lock.json")
    for p in ("TOP","MuToR","LightMTP"):
        last=data(DATA/f"{p}_gpu_receipt.json")
        assert last["status"]=="PASS"
    digest=dict(stage_requests=dict(totals),distinct_arm_decode_cells=len(seen),
        unique_requests=sum(totals.values()),same_request_roster_size=common,stage_held_s=dict(limits),
        campaign_held_s=sum(limits.values()),init_sha=init["initial_sha"],status="PASS")
    dump(DATA/"verification.json",digest)
    print(digest)


if __name__=="__main__":
    verify()
