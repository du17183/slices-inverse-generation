"""Run P47/P30 decoding with only the original H1, including all controls."""
import argparse

import resources47
from resources49 import device, guard
from sequential49 import SequentialMTP
from study49 import DATA, PLAN, RUNS, data, key, weight


def decodes(arm):
    return ("C2","C0") if key("order",arm)%2 else ("C0","C2")


def run(arm,smoke):
    resources47.guard=guard
    resources47.device=device
    import sample47 as prior
    alias={"M0":"A0","M1":"A1"}.get(arm,arm)
    parent=RUNS/("smoke" if smoke else "pilot")/arm
    roster=data(DATA/"requests.json")
    if smoke:
        roster=[dict(r,request_id=f"P49-smoke-{i:04d}",rng=key("smoke",r["batch_id"])%2**32)
                for i,r in enumerate(roster[:PLAN["smoke_requests"]])]
        step=PLAN["smoke_updates"]
        p=RUNS/f"smoke_{arm}"/f"step_{step}"
        model=(p/"model.pt",data(p/"identities.json")["model_sha"],step)
    else:
        roster=roster[:data(DATA/"measured_budget.json")["requests"]]
        model=weight(arm)
    orig=prior.data
    std=prior.Replica
    package=prior.package

    def inputs(p):
        if p==DATA/"roster.json":
            return roster
        if p==DATA/"operation_order.json":
            return [{"arm":alias,"decodes":decodes(arm)}]
        return orig(p)

    if arm in ("M3","M4","M3T"):
        prior.Replica=lambda unused,seed:SequentialMTP("M4" if arm=="M4" else "M3")
    else:
        prior.Replica=std
    prior.DATA=DATA
    prior.data=inputs
    prior.PLAN=PLAN
    prior.root=lambda unused:parent
    prior.weight_path=lambda unused:model

    def identify(block,dec,ids,flags,grammar,digest,unused):
        block=dict(block,id=f"P49:{arm}:{block['requests'][0]['candidate_id']}")
        yield from package(block,dec,ids,flags,grammar,digest,f"P49:{arm}")

    prior.package=identify
    prior.main(alias)
    for dec in decodes(arm):
        t=data(parent/dec/"decode_timing.json")
        assert t["requests"]==len(roster) and t["weight_sha"]==model[1] and not t["future_heads_called"]
        if smoke and t["raw_readout_ok"]<len(roster)//2:
            raise RuntimeError(f"P49 smoke endpoint gate {arm} {dec}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.arm,a.smoke)
