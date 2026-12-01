"""Reuse the frozen P47/P30 H1-only sampler on a new paired roster."""
import argparse

import resources47
from resources48 import device, guard
from study48 import DATA, PLAN, RUNS, checkpoint, data, seed


def run(arm, cohort):
    resources47.guard = guard
    resources47.device = device
    import sample47
    alias = {"Frozen": "A0", "W0": "A1"}.get(arm, arm)
    smoke = cohort == "smoke"
    base = RUNS / cohort / arm
    roster = data(DATA / f"requests_{'dev' if smoke else cohort}.json")
    if cohort == "pilot":
        count = data(DATA/"smoke_budget.json")["pilot_count"]
        roster = roster[:count]
    if smoke:
        roster = [dict(row,request_id=f"P48-smoke-{i:04d}",rng=seed("smoke",row["batch_id"])%2**32)
                  for i,row in enumerate(roster[:PLAN["smoke_requests"]])]
        p = RUNS / f"smoke_{arm}" / f"step_{PLAN['smoke_updates']}"
        ck = p/"model.pt", data(p/"identities.json")["model_sha"], PLAN["smoke_updates"]
    else:
        ck = checkpoint(arm)
    order = ("C2","C0") if seed("order",arm)%2 else ("C0","C2")
    original_data = sample47.data

    def inputs(path):
        if path == DATA / "roster.json":
            return roster
        if path == DATA / "operation_order.json":
            return [dict(arm=alias,decodes=order)]
        return original_data(path)

    sample47.DATA = DATA
    sample47.PLAN = PLAN
    sample47.data = inputs
    sample47.root = lambda unused: base
    sample47.weight_path = lambda unused: ck
    sample47.main(alias)
    for d in order:
        clock = data(base/d/"decode_timing.json")
        assert clock["requests"] == len(roster) and clock["weight_sha"]==ck[1]
        if smoke and clock["raw_readout_ok"] < len(roster)//2:
            raise RuntimeError(f"P48 endpoint smoke gate {arm} {d} {clock}")


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm")
    cli.add_argument("cohort",choices=("smoke","dev","pilot"))
    a=cli.parse_args()
    run(a.arm,a.cohort)
