"""Verify and archive P42 reporting and selection artifacts."""
from pathlib import Path
import re

from common42 import *

audit=read(DATA/"audit.json")
train=audit["descriptive"]["train"]
result=read(DATA/"model_results.json")["results"]
probe=read(DATA/"probe.json")
sha_lock=read(DATA/"frozen_sources_sha.json")
assert all(sha(ROOT/key)==value for key,value in sha_lock.items())
for a in (HERE/"config/PREREG_SHA256").read_text().splitlines():
    h,path=a.split(maxsplit=1)
    assert sha(HERE/path)==h,path
manifest=csvrows(DATA/"crystal_group_manifest.csv")
stable={x["group"]:x for x in manifest}
assert len(manifest)==len(stable)==2085 and all(x["retained"]=="True" for x in manifest)
assert len({r["crystal_identity"] for r in manifest})==2085
assert all(r["same_protocol"]=="False" and r["classification"]=="SNAPSHOT_TRACEABLE" for r in csvrows(DATA/"property_provenance_manifest.csv"))
assert not csvrows(DATA/"label_conflicts.csv")
splits=read(DATA/"cross_validation_splits.json")
nested=read(DATA/"nested_residual_splits.json")
table_size=0
for scope,cohorts in splits.items():
    for rec, sub in zip(cohorts,nested[scope],strict=True):
        tr,va=set(rec["fitting"]),set(rec["evaluation"])
        assert not tr&va and all(stable[i]["split"]=="train" for i in tr)
        assert rec["fold"]==sub["outer_fold"]
        rows=[g for f in sub["folds"] for g in f["evaluation"]]
        assert len(rows)==len(set(rows)) and set(rows)==tr
        elem=lambda part:{stable[i]["comp_key"] for i in part}
        if scope.endswith("_A"): assert not elem(tr)&elem(va)
        else: assert elem(va)<=elem(tr)
        table_size+=len(va)
oof=csvrows(DATA/"oof_predictions.csv")
held=csvrows(DATA/"locked_validation_predictions.csv")
assert len(oof)==1847+55 and len(held)==236+2 and len(oof)+len(held)==table_size
for r in oof+held:
    assert abs(float(r['actual'])-float(r['composition_OOF'])-float(r['residual_C']))<1e-12
assert len(csvrows(DATA/"ranked_candidates.csv"))==15
assert probe["ranking"]["B"]["0.0"]["groups"]==1
assert probe["ranking"]["B"]["0.0"]["models"]["F5_K1"]["direction_accuracy"]["ci"] is None
assert read(HERE/"figures/composition_energy.alignment.json")["verdict"]=="PASS"
assert "verdict: PASS" in (HERE/"logs/figure_collision.log").read_text()
assert "verdict: PASS" in (HERE/"logs/figure_pdf_text.log").read_text()
assert min(train["groups_ge2"],train["groups_verified_same_protocol"])==0

summary=[]
def row(scope,metric,n,value,interval=None,unit="",status="MEASURED"):
    summary.append(dict(scope=scope,metric=metric,n=n,point=value,
                         ci_low=interval[0] if interval else None,ci_high=interval[1] if interval else None,
                         unit=unit,status=status,gpu_hours=0))
def mrow(s,name,n,x,unit="",status="MEASURED"):
    row(s,name,n,x["point"],x["ci"],unit,status)
row("P26 P27 Train","independent_compositions",1847,train["compositions"],unit="compositions")
row("P26 P27 Train","groups_ge2",train["compositions"],train["groups_ge2"],unit="compositions",status="FAIL_SIZE")
row("P26 P27 Train","groups_ge3",train["compositions"],train["groups_ge3"],unit="compositions")
row("P26 P27 Train","pair_same_protocol_verified",29,train["pairs_verified_same_protocol"],unit="pairs",status="FAIL_PROVENANCE")
row("train repeats","span_median",27,train["energy"]["span"]["median"],train["energy"]["span"]["median_ci"],"eV/atom")
for k in ("OOF_A","OOF_B","LOCKED_VAL_A","LOCKED_VAL_B"):
    x=result[k]
    for name in ("C","B3","F5_K1","R_controls","R_all","B_peer"):
        if name in x["models"]:
            mrow(k,name+"_MAE",x["n"],x["models"][name]["mae"],"eV/atom")
            mrow(k,name+"_R2",x["n"],x["models"][name]["r2"])
    for name in ("R_all_minus_R_controls","R_all_minus_B_peer","F5_K1_minus_B3"):
        if name in x["paired_comp_bootstrap"]:mrow(k,name,x["n"],x["paired_comp_bootstrap"][name],"eV/atom")
mrow("PAIR_A","F5_direction_accuracy",27,probe["ranking"]["A"]["0.0"]["models"]["F5_K1"]["direction_accuracy"])
mrow("PAIR_B","F5_direction_accuracy",1,probe["ranking"]["B"]["0.0"]["models"]["F5_K1"]["direction_accuracy"],status="UNINFORMATIVE_SINGLE_GROUP")
row("P42","new_generation_or_gpu_h",0,0,status="P43_D_ONLY")
table(HERE/"reports/P42_experiment_summary.csv",summary)
dump(DATA/"decision.json",dict(selected="P43-D",current_algorithm="STOP",backup=None,
    n_train=1847,n_train_compositions=train["compositions"],n_train_multi=train["groups_ge2"],
    n_strict_same_protocol_pairs=0,algorithm_proposals="BLOCKED",gpu_h=0.,generation_requests=0,new_neural_training=False))
deliver=list((HERE/"reports").glob("P42_*"))
assert len(deliver)==13
for f in [p for p in deliver if p.suffix==".md"]+[HERE/"README.md"]:
    for url in re.findall(r"\]\(([^()]+)\)",f.read_text()):
        t=url.split("#",1)[0]
        if t and "://" not in t and t!="SHA256SUMS":
            assert (f.parent/t).exists(),(f,t)
dump(DATA/"archive_verification.json",dict(status="PASS",historical_input_shas=len(sha_lock),
     prereg_shas=2,crystal_identity_rows=len(manifest),oof_rows=len(oof),heldout_rows=len(held),candidate_cards=15,
     reports=len(deliver),neural_training=0,gpu_h=0,group_leakage=False,source_conflicts=0,figure_quality="PASS"))
print("P42 verified",len(deliver),len(sha_lock),len(oof),len(held))
