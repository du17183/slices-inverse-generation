"""Rebind only frozen sampler inputs and output directory for a P52 seed/arm."""
import argparse

from arch46 import Replica
from common52 import DATA, DESIGN, PLAN, ROOT, RUNS, derived, digest, load
from resource52 import device, guard
from top50 import TOP

def weight(arm,s):
    if arm in ("T0","T1"):
        where=RUNS/"train"/str(s)/arm/f"step_{DESIGN['selection_update']}"
        return where/"model.pt",load(where/"identities.json")["model_sha"],DESIGN["selection_update"]
    record=load(DATA/"frozen_inputs.json")["controls"][str(s)][arm]
    return ROOT/record["path"],record["sha256"],record["step"]

def run(arm,s):
    import sample47 as frozen
    frozen.device=device
    frozen.guard=guard
    model_weight=weight(arm,s)
    assert digest(model_weight[0])==model_weight[1]
    roster_file=DATA/f"requests_{s}.json"
    assert digest(roster_file)==load(DATA/"frozen_inputs.json")["requests"][str(s)]
    roster=load(roster_file)
    alias="A0" if arm=="Frozen" else "A1" if arm=="MLE" else arm
    loc=RUNS/"generation"/str(s)/arm
    decode_order=("C2","C0") if derived("decode-order",s)%2 else ("C0","C2")
    previous_data=frozen.data
    previous_package=frozen.package
    def inputs(p):
        if p==DATA/"roster.json":
            return roster
        if p==DATA/"operation_order.json":
            return [dict(arm=alias,decodes=decode_order)]
        return previous_data(p)
    def model(unused,seed):
        if arm in ("T0","T1"):
            return TOP()
        return Replica("M0" if arm=="Frozen" else "M1" if arm=="MLE" else "M3",s)
    def package(block,op,ids,flags,grammar,sha,unused):
        prefix=f"P52:{s}:{arm}"
        normalized=dict(block,id=f"{prefix}:{block['requests'][0]['candidate_id']}",train_seed=s)
        yield from previous_package(normalized,op,ids,flags,grammar,sha,prefix)
    frozen.DATA=DATA
    frozen.PLAN=PLAN
    frozen.data=inputs
    frozen.root=lambda _:loc
    frozen.weight_path=lambda _:model_weight
    frozen.Replica=model
    frozen.package=package
    frozen.main(alias)
    for d in decode_order:
        report=load(loc/d/"decode_timing.json")
        raw=load(loc/d/"raw.json")
        assert report["requests"]==len(roster) and not report["future_heads_called"]
        assert [(r["request_id"],r["rng_seed"],r["weight_sha"]) for r in raw]==[(r["request_id"],r["rng"],model_weight[1]) for r in roster]

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=DESIGN["arms"])
    parser.add_argument("seed",type=int)
    a=parser.parse_args()
    run(a.arm,a.seed)
