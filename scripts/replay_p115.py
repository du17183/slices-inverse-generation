#!/usr/bin/env python3
"""Reproduce the published P115 selection and paired estimates from archived numeric pools."""
import csv
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "archive/project/experiments"
sys.path.insert(0, str(EXPERIMENTS / "P111_diversity_preserving_generation/src"))
sys.path.insert(0, str(EXPERIMENTS / "P115_c2_d4_integrated_validation/src"))
from select111 import measure, take

REPLAY = ROOT / "artifacts/final_results/P115/replay"
CELLS = {"A": ("C0", "D2"), "B": ("C0", "D4"), "C": ("C2", "D2"), "D": ("C2", "D4")}
METRICS = ("valid", "unique_ratio", "geometry", "eform_hit", "gap_hit", "joint")
NI_GUARDS = ("valid", "eform_hit", "gap_hit", "joint")
BOOTSTRAPS = 20_000
SEEDS = (9301, 9302, 9303)

def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def check_row(observed, expected):
    for key in (*METRICS, "eligible_n"):
        if not math.isclose(float(observed[key]), float(expected[key]), rel_tol=0, abs_tol=1e-12):
            raise AssertionError((key, observed[key], expected[key]))
    if observed["selected_ids"] != json.loads(expected["selected_ids"]):
        raise AssertionError("Selection order differs from frozen result")
    for key in ("fallback", "maxmin", "quality_anchor"):
        if key in observed and observed[key] != int(expected[key]):
            raise AssertionError((key, observed[key], expected[key]))

def contrasts(raw, selected, targets):
    rng=np.random.default_rng(1152026)
    n=len(targets)
    boot=rng.multinomial(n,np.repeat(1/n,n),size=BOOTSTRAPS)
    signs=2*rng.integers(0,2,size=(BOOTSTRAPS,n))-1
    out={}
    contrasts=[
        ("C2−C0",raw,{"C2":1,"C0":-1},("valid","eligible_n")),
        ("B−A",selected,{"B":1,"A":-1},METRICS),
        ("D−C",selected,{"D":1,"C":-1},METRICS),
        ("D−A",selected,{"D":1,"A":-1},METRICS),
        ("Interaction",selected,{"D":1,"C":-1,"B":-1,"A":1},("valid","unique_ratio","geometry")),
    ]
    for name, arr, weights, fields in contrasts:
        for field in fields:
            terms=tuple(weights)
            x=np.array([[[arr[seed,target,arm][field] for arm in terms] for target in targets] for seed in SEEDS])
            w=np.array([weights[t] for t in terms])
            pre=x @ np.maximum(-w,0.)
            post=x @ np.maximum(w,0.)
            d=(post-pre).mean(axis=0)
            diff=boot@d/n
            delta=float(d.mean())
            base=float(pre.mean())
            perm=signs@d/n
            out[name,field] = (delta, np.quantile(diff,[.025,.975]), float(np.quantile(diff,.05/8)),
                               delta/base if base>0 else None,
                               (1+int(np.count_nonzero(np.abs(perm)>=abs(delta)-1e-14)))/(1+len(signs)))
    return out

def run():
    pools=json.loads(gzip.decompress((REPLAY/"pools.json.gz").read_bytes()))
    before=records(REPLAY/"pools_by_target_seed.csv")
    after=records(REPLAY/"selected_by_target_seed.csv")
    b_ref={(int(r["seed"]),r["target"],r["decode"]):r for r in before}
    a_ref={(int(r["seed"]),r["target"],r["cell"]):r for r in after}
    assert len(b_ref)==len(pools)==624 and len(a_ref)==1248
    raw,selected={},{}
    for pool in pools:
        seed,target,decode=pool["seed"],pool["target"],pool["decode"]
        rows=pool["rows"]
        assert len(rows)==8
        eligible=sum(bool(r["valid"] and r["fingerprint"] and r["score"] is not None and r["P0_error"]<=.35) for r in rows)
        result=measure(pool,list(range(8)),8)|{"eligible_n":eligible}
        key=(seed,target,decode)
        check_row(result,b_ref[key])
        raw[key]=result
        for cell,(arm,selector) in CELLS.items():
            if arm!=decode:
                continue
            chosen,why=take(rows,pool["distance"],selector,3,seed,target)
            assert len(set(chosen))==3
            result=measure(pool,chosen,8)|{"eligible_n":eligible,
                "fallback":sum(r["reason"]=="quality-fallback" for r in why),
                "maxmin":sum(r["reason"]=="MaxMin" for r in why),
                "quality_anchor":sum(r["reason"]=="quality-start" for r in why)}
            key=(seed,target,cell)
            check_row(result,a_ref[key])
            selected[key]=result
    print("P115 CPU replay: 624 pools; 4,992 candidate slots; 1,248 selection blocks")
    print("| Arm | Slots | Valid CIF | Unique valid | Mean geometry distance | Joint proxy hit |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for cell,(a,b) in CELLS.items():
        rows=[r for (*_,c),r in selected.items() if c==cell]
        values=np.mean([[r[k] for k in METRICS] for r in rows],axis=0)
        print(f"| {a}+{b} | {len(rows)*3} | {values[0]:.2%} | {values[1]:.2%} | {values[2]:.5f} | {values[5]:.2%} |")
    targets=sorted({t for _,t,_ in raw})
    assert len(targets)==104
    effects=contrasts(raw,selected,targets)
    ref_path=ROOT/"artifacts/final_results/P115/data/test/effects.csv"
    ref={(x["contrast"],x["metric"]):x for x in records(ref_path)}
    for key,(delta,ci,guard,rel,p) in effects.items():
        old=ref[key]
        expected=[float(old["delta"]),*json.loads(old["ci95"]),float(old["simultaneous_lcb_8"])]
        assert np.allclose([delta,*ci,guard],expected,rtol=0,atol=1e-11),key
        for x,field in [(rel,"relative"),(p,"p")]:
            if x is not None:
                assert abs(x-float(old[field]))<1e-11,(key,field)
    groups=(
        ((name,"geometry") for name in ("B−A","D−C")),
        (("Interaction",key) for key in ("valid","unique_ratio","geometry")),
    )
    for keys in groups:
        ordered=sorted(keys,key=lambda k:effects[k][4])
        previous=0.
        for i,key in enumerate(ordered):
            previous=min(1.,max(previous,(len(ordered)-i)*effects[key][4]))
            assert math.isclose(previous,float(ref[key]["holm_p"]),abs_tol=1e-12),key
    for name in ("B−A","D−C"):
        md=effects[(name,"geometry")]
        assert md[1][0]>0 and md[3]>=.10
        assert effects[(name,"unique_ratio")][1][0]>=0
        assert all(effects[(name,k)][2]>-.02 for k in NI_GUARDS)
    raw_effect=effects["C2−C0","valid"]
    assert raw_effect[1][0]>0
    structure_ledger=EXPERIMENTS/"P115_c2_d4_integrated_validation/data/test/global_unique_ledger.csv"
    rec=records(structure_ledger)
    unique={cell:len({(x["target"],x["e3_pooled_class"]) for x in rec if x["cell"]==cell}) for cell in CELLS}
    assert unique=={"A":493,"B":554,"C":590,"D":656},unique
    print("Cross-training-seed unique CIFs (from archived E3 matches):",unique)
    print("PASS: selected IDs, slot metrics, paired 95% intervals, Holm correction and simultaneous quality guardrails reproduce.")
    print(f"C2 raw valid CIF difference {raw_effect[0]:.2%}; C2+D4 geometry relative gain {effects['D−C','geometry'][3]:.2%}")

if __name__=="__main__":
    run()
