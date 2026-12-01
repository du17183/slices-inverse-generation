"""Cross-check identities, denominators, decision gates, and output links."""
import json
import re

import numpy as np
import pandas as pd

from data_audit import OUT
from search import BUDGETS, METHODS, RANDOM_SEEDS, TARGETS, TOL


def read(name):
    return json.loads((OUT/name).read_text())


def verify():
    meta=read("audit/row_identity.json")
    fc=np.load(OUT/"predictors/forecasts.npz")
    assert len(meta)==len({m["id"] for m in meta})==2379
    part=tuple(fc[s] for s in ("train","val_dev","val_cal","test"))
    assert tuple(map(len,part))==(1903,119,119,238)
    assert len(set(np.concatenate(part)))==2379
    expected=np.load(OUT/"audit/features.npz")["y"]
    raw=pd.read_csv(OUT/"predictors/heldout_predictions.csv")
    assert raw.groupby(["split","property"]).size().to_dict()=={
        (fold,p):n for fold,n in (("val_dev",119),("val_cal",119),("test",238)) for p in ("eform","gap")}
    test_members={meta[i]["id"]:i for i in fc["test"]}
    selection=pd.read_csv(OUT/"candidate_search/selection_records.csv")
    nrows=4*(len(METHODS)+len(RANDOM_SEEDS))*sum(BUDGETS)
    assert len(selection)==nrows
    for (_,k,_,_), group in selection.groupby(["target_id","budget","method","seed"]):
        assert len(group)==group.id.nunique()==k
    correct=expected[[test_members[i] for i in selection.id]]
    assert np.allclose(correct,selection[["ef_truth","eg_truth"]])
    target=TARGETS[selection.target_id]
    truth_hit=np.all(np.abs(correct-target)<=TOL,axis=1)
    assert truth_hit[(selection.method=="A1_point")&(selection.budget==16)].sum()==10
    assert truth_hit[(selection.method=="A3_joint_PoI")&(selection.budget==16)].sum()==13
    agg=pd.read_csv(OUT/"candidate_search/aggregated_results.csv")
    assert not agg.loc[agg.cohort.eq("test_fixed")&agg.k.eq(16),"prespecified_effect_gate"].any()
    cohort=pd.read_csv(OUT/"reconstruction/available_reconstruction_records.csv")
    assert len(cohort)==5200 and not cohort.duplicated(["cohort","candidate_id"]).any()
    assert cohort.full_endpoint.sum()==3832 and cohort.dft_complete.sum()==0
    assert sum(cohort.final_exists == True)==3832
    model=read("audit/local_checkpoints.json")
    assert len(model)==len({m["sha256"] for m in model})==6
    for m in model:
        assert m["strict_cpu_tensor_load"]=="PASS" and m["matches_split_full_vocab"] and not m["validated_forward_in_P9"]
    assert (OUT/"audit/prior_hashes_before.log").read_bytes()==(OUT/"audit/prior_hashes_after.log").read_bytes()
    assert '"verdict": "PASS"' in (OUT/"candidate_search/pareto_front.collision.json").read_text()
    for md in OUT.rglob("*.md"):
        for link in re.findall(r"\]\(([^()]+)\)",md.read_text()):
            if link.startswith(("https://","http://","#")):
                continue
            assert (md.parent/link.split("#")[0]).exists(), (md.name,link)
    print(f"PASS: 2379 identities, {nrows} selection rows, 5200 historical requests, six checkpoints, report links, fig QA, before/after archive hashes")


if __name__=="__main__":
    verify()
