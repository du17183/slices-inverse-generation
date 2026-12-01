"""Seal identity, scope, report and numeric consistency checks."""
from collections import Counter
import re
import subprocess

import numpy as np
from sklearn.metrics import average_precision_score

from common53 import DATA,ROOT,digest,dump,load,readlines
from prefix54 import HOME54,OUT,STAGES
from features54 import VALID_LOOP

def verify_identity():
    old=HOME54.parent/"P53_periodic_graph_relation_prediction"
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=old,check=True)
    assert digest(old/"SHA256SUMS")== (OUT/"p53_archive_before.sha256").read_text().split()[0]
    assert digest(old/"SHA256SUMS")== (OUT/"p53_archive_after.sha256").read_text().split()[0]
    locked=load(DATA/"input_sha256.json")
    for path,sha in locked.items():
        assert digest(ROOT/path)==sha,path
    specs=load(DATA/"source_versions.json")
    for repo,expected in specs.items():
        actual=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"repositories"/repo,text=True).strip()
        assert actual==expected, (repo,actual,expected)
    for sub in ("src","data","reports"):
        for new in (HOME54/"p53_copy"/sub).iterdir():
            before=old/sub/new.name
            if new.is_file():
                assert before.is_file(),new
                assert not new.samefile(before),new
    return dict(archive_entries=len((old/"SHA256SUMS").read_text().splitlines()),
                all_historical_input_sha256=len(locked),source_commits=specs)

def verify_stages():
    own={}
    for k in STAGES:
        summary=load(OUT/f"stage_{k}_results.json")
        index=load(OUT/f"stage_{k}_val_groups.json")
        key=[x["group"] for x in index]
        assert len(set(key))==len(key)==summary["val_crystals"]
        with np.load(OUT/f"stage_{k}_predictions.npz",allow_pickle=False) as arr:
            p=arr["endpoints"]
            valid=(p[:,0]!=p[:,1])[:,None]|VALID_LOOP[None,:]
            y=arr["target_multiplicity"]
            truth=y.any(1)
            assert not y[~valid].any()
            assert int(y[valid].sum())==summary["validation_candidate_targets"]["remaining"]
            assert int(valid.sum())==summary["typed"]["B5"]["candidates"]
            for name in arr.files:
                if name in ("endpoints","target_multiplicity"): continue
                a=arr[name]
                assert np.isfinite(a).all() and (a>=0).all() and (a<=1).all(),name
            for name in ["B0","B1","B2","B3","B4","B5","B6"]:
                a=arr[name]
                metric=summary["pair"][name]
                ap=[];exact=0
                for case in index:
                    selection=slice(*case["candidate_local"])
                    t=truth[selection];q=a[selection]
                    if t.any(): ap.append(average_precision_score(t,q))
                    exact+=np.array_equal(q>=.5,t)
                assert abs(np.mean(ap)-metric["macro_ap"])<1e-12
                assert exact==metric["exact"]
            assert np.array_equal(arr["B6"],truth)
            assert index[0]["candidate_local"][0]==0 and index[-1]["candidate_local"][1]==len(p)
            own[k]=dict(groups=len(key),pairs=len(p),typed_candidates=int(valid.sum()),visible_future=int(y.sum()),
                        native_npz_keys=arr.files)
        of=[set(f["fold_validation_groups"]) for f in summary["cv"]]
        assert len(of)==4 and sum(map(len,of))==len(set.union(*of))==summary["train_crystals"]
        assert not set(key)&set.union(*of)
    return own

def main():
    digest_gate=digest(HOME54/"reports/P54_preregistered_gpu_gate.md")
    assert digest_gate==(OUT/"preregistered.sha256").read_text().split()[0]
    scope=load(OUT/"decision.json")
    assert scope["preregistered_sha"]==digest_gate and not scope["p55_gpu"]
    requested=set(re.findall(r"reports/P54_[A-Za-z0-9_]+\.(?:md|csv)",(OUT/"protocol.md").read_text()))
    assert len(requested)==18 and all((HOME54/p).is_file() for p in requested)
    found=Counter()
    for p,t in zip(readlines(OUT/"prefix_states.jsonl.gz"),readlines(OUT/"future_targets.jsonl.gz"),strict=True):
        assert p["key"]==t["key"] and set(p).isdisjoint(set(t)-{"key"})
        found[p["split"]]+=1
    assert sum(found.values())==39154 and set(found)=={"train","val"}
    result=dict(status="PASS",identity=verify_identity(),archive_reports=len(requested),rows=dict(found),arrays=verify_stages(),
                preregistered_sha=digest_gate)
    dump(OUT/"verification.json",result)
    print("PASS",result,flush=True)

if __name__=="__main__":
    main()
