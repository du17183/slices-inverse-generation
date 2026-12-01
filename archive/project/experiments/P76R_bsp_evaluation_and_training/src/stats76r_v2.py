"""Paired evaluator statistics and the frozen P76-R admission decision."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge

OUT=Path(__file__).resolve().parents[1]
P76=OUT.parent/"P76_bidirectional_structure_property_mattergpt"
sys.path.insert(0,str(P76/"src"))
from benchmark import P65, cluster_ci, features, formula_key, metrics, number, ranking, read
sys.path.pop(0)
from data76r import composition_bin, csv_save, save


def vector(formula):
    if formula=="NaN":
        return features("Na1 N1")
    return features(formula)


def extrows():
    split=json.loads((OUT/"manifests/P76R_evaluation_split.json").read_text())
    ordered=[json.loads(line) for line in (OUT/"provenance/evaluation_structures.jsonl").open()]
    rows={r["material"]:r for r in ordered}
    for k in ("ALIGNN","P0"):
        records=[json.loads(s) for s in (OUT/"evaluators"/f"D1D3_{k}.jsonl").open()]
        if [r["material"] for r in ordered]!=[r["material"] for r in records]:
            raise ValueError("Evaluator output order/length mismatch")
        for rec in records:
            r=rows[rec["material"]]
            if r["final_structure_sha256"]!=rec["structure_sha"]:
                raise ValueError("Evaluator output structure mismatch")
            r[k]=rec["prediction_eV_per_atom"]
            r[k+"_error"]=rec["error"]
    train=[r for r in read(P65/"local_training_and_calibration_manifest.csv") if r["source"]=="project_train"]
    X=np.stack([vector(r["formula"]) for r in train])
    supported=X.any(0)
    fit=Ridge(alpha=1).fit(X[:,supported],[float(r["target"]) for r in train])
    train_forms={composition_bin(r["formula"]) for r in train}
    for r in ordered:
        r.update(target=r["source_eform_eV_atom"],cif_sha=r["final_structure_sha256"],
           Composition_Ridge=float(fit.predict(vector(r["formula"])[None,supported])[0]),
           strict_composition_holdout=composition_bin(r["formula"]) not in train_forms)
        if r["formula"]=="NaN":
            r["formula"]="Na1 N1"
    d1=[rows[mid] for mid in split["D1"]]
    d3=[rows[mid] for group in split["D3"].values() for mid in group]
    assert len({r["material"] for r in d1})==len(d1)
    assert len({r["material"] for r in d3})==len(d3)
    return d1,d3,[r for r in d1 if r["strict_composition_holdout"]],len(train)


def d2rows():
    results=defaultdict(list)
    for line in (P76/"evaluators/alignn_rows.jsonl").open():
        r=json.loads(line)
        if r["ALIGNN_eform_exposure"]!="absent_exact_id":
            continue
        if r["panel"] not in {"project_test","official_MP20_repeated_formula"}:
            continue
        r.update(ALIGNN=r["ALIGNN_eform"],P0=number(r["P0"]),Composition_Ridge=number(r["Composition_Ridge"]),target=number(r["target"]))
        results["D2_"+r["panel"]].append(r)
    return results


def main():
    d1,d3,held,ntrain=extrows()
    named=dict(D1=d1,D1_composition_heldout=held,D3=d3,**d2rows())
    scores,windows,ranks=[],[],[]
    for key,panel in named.items():
        for method in ("ALIGNN","P0","Composition_Ridge"):
            x,y=metrics(key,panel,method)
            scores.append(x)
            windows.extend(y)
            ranks.extend(ranking(key,panel,method))
    csv_save("evaluators/P76R_metrics.csv",scores)
    csv_save("evaluators/P76R_windows.csv",windows)
    csv_save("evaluators/P76R_same_composition.csv",ranks)
    s=next(r for r in scores if r["panel"]=="D1" and r["method"]=="ALIGNN")
    w=next(r for r in windows if r["panel"]=="D1" and r["method"]=="ALIGNN" and r["half"]==.35)
    q=next(r for r in ranks if r["panel"]=="D3" and r["method"]=="ALIGNN" and r["min_abs_dy"]==.05)
    identity=json.loads((OUT/"provenance/alignn_exposure_bank_identity.json").read_text())
    min_groups_complete=(q["groups"]>=20 and q["pairs"]>=40 and q["ranking_ci"] and q["ranking_ci"][0]>.5)
    quality={
        "minimum_n":s["requested"]>=100, "complete_official_identity":not identity["missing_alignn_ids"],
        "inference_coverage":s["coverage"]>=.95, "MAE":s["mae"]<=.175,
        "composition_comparator_ci":s["ridge_mae_minus_method_ci"][0]>0,
        "events":w["tp"]+w["fn"]+w["positive_failed"]>=20 and w["tn"]+w["fp"]>=20,
        "window_precision":w["precision"] is not None and w["precision"]>=.80,
        "window_recall":w["recall"] is not None and w["recall"]>=.80,
    }
    status=("GO" if min_groups_complete else "CONDITIONAL GO") if all(quality.values()) else "STOP"
    result=dict(status=status,eligibility={k:bool(v) for k,v in quality.items()},
        same_composition_pass=bool(min_groups_complete),D1=s,window=w,D3=q,composition_train_n=ntrain)
    receipt=(OUT/"evaluators/admission_metrics.json")
    pending=receipt.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pending.replace(receipt)
    print(status,quality,d1[0]["material"] if d1 else "empty",w,q,flush=True)


if __name__=="__main__":
    main()
