"""Two-card validation by whole checkpoint, retaining GPU0 training."""
import argparse

import inference80
import genx
import torch
from data45 import STOI
from constraints import Grammar
from common80 import GPU,OUT,dump,read,sha
from panel80 import make_roster,original,phase_manifest,phase_roster

DEVICES={0:GPU,6:"GPU-REDACTED"}


def timing(card):
    inference80.train80.bind(f"dual-calibration-{card}")
    g=Grammar(STOI)
    rows=make_roster("dual-parity",60)
    model,_=inference80.load_model(original())
    delta=genx.kv_check(model,g,rows)
    batches=[]
    for i in range(0,len(rows),20):
        batches.append(genx.generate_block(model,g,rows[i:i+20],"A0",original()["sha256"],"p80-dual-parity"))
    data=dict(card=card,seed=[r["rng"] for r in rows[::20]],roster=rows,kv_delta=delta,results=batches)
    dump(OUT/"manifests"/f"gpu{card}_parity.json",data)
    print("CARD",card,"times",[x["timing"]["held_segment_s"] for x in batches],flush=True)


def plan(name):
    import math
    import statistics
    a=read(OUT/"manifests/gpu0_parity.json")
    b=read(OUT/"manifests/gpu6_parity.json")
    assert a["roster"]==b["roster"]
    for i,j in zip(a["results"],b["results"],strict=True):
        assert i["weight_sha"]==j["weight_sha"]
        for x,y in zip(i["records"],j["records"],strict=True):
            assert all(x[k]==y[k] for k in ("token_ids","first_eos","slices","target_system","condition"))
    rv={str(x["card"]):statistics.median(r["timing"]["held_segment_s"] for r in x["results"]) for x in (a,b)}
    used={r["rng"] for n in ("dev","test","equal") if (OUT/"manifests"/f"{n}_requests.json").exists()
          for r in read(OUT/"manifests"/f"{n}_requests.json")}
    assert not used.intersection(a["seed"])
    assignments={k:[] for k in rv}
    n=len(phase_roster(name))
    pred={k:0. for k in rv}
    for case in phase_manifest(name):
        card=min(pred,key=lambda x:pred[x]+rv[x]*n/20+5)
        pred[card]+=rv[card]*n/20+5
        assignments[card].append(case)
    leases={k:math.ceil(max(120,pred[k]*1.9+45)) for k in assignments if assignments[k]}
    dump(OUT/name/"configs/device_dispatch.json",dict(allocation=assignments,leases=leases,expected_wall_s=pred,
        batch20_s=rv,parity_n=60,parity_pass=True,
        evidence={str(x["card"]):sha(OUT/"manifests"/f"gpu{x['card']}_parity.json") for x in (a,b)}))
    print("DISPATCH",name,len(phase_manifest(name)),assignments,leases,flush=True)


def run(name,card):
    manifest=phase_manifest(name)
    dispatch=read(OUT/name/"configs/device_dispatch.json")
    assert dispatch["parity_pass"]
    assert len([v for values in dispatch["allocation"].values() for v in values])==len(manifest)
    keys=dispatch["allocation"][str(card)]
    config={k:manifest[k] for k in keys}
    assert config
    # Authenticate the full manifest even when this worker receives only one subset.
    p=OUT/name/"configs/cases.json"
    original_manifest=inference80.phase_manifest
    expected=read(OUT/name/"configs/execution_lock.json")
    assert sha(p)==expected["cases_sha256"]
    inference80.phase_manifest=lambda stage:config if stage==name else original_manifest(stage)
    print("CUDA CARD",card,"CASES",keys,flush=True)
    try:
        inference80.run(name)
        actual="GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        assert actual==DEVICES[card]
        for key,info in config.items():
            dump(OUT/name/"generation"/key/"device_receipt.json",dict(card=card,uuid=actual,sha256=info["sha256"]))
    finally:
        inference80.phase_manifest=original_manifest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",choices=("timing","plan","run"))
    p.add_argument("--card",type=int,choices=DEVICES)
    p.add_argument("--phase",choices=("dev","test","equal"))
    a=p.parse_args()
    if a.work=="timing":
        timing(a.card)
    elif a.work=="plan":
        plan(a.phase)
    else:
        run(a.phase,a.card)
