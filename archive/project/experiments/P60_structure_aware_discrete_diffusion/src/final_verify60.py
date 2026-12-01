"""Audit inputs, saved endpoints, card release, and stated deliberables."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess

from common60 import EXP, HERE, ROOT, dump, load, sha


def receipt_inputs():
    paths=(ROOT/"scripts/evaluate.py",ROOT/"scripts/property_proxy.py",
           ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py",
           ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py",
           ROOT/"p15_20261122/src/constraints.py",
           EXP/"P30_constrained_curriculum/src/mask30.py",EXP/"P30_constrained_curriculum/src/sample30.py",
           EXP/"P43_structured_sequence_research/scripts/event43.py",EXP/"P45_advanced_sequence_architecture/src/mtp45.py",
           EXP/"P46_mtp_k2_replication/src/arch46.py",EXP/"P17_cross_attention/src/kv.py",
           EXP/"P38_token_level_diversity_attribution/src/geometry38.py",EXP/"P28_fudge_mbr/src/mbr28.py",
           EXP/"P46_mtp_k2_replication/runs/seed_42/M3/step_2000/model.pt",
           EXP/"baseline_eform_seed42/baseline.pt",EXP/"baseline_eform_seed42/vocab.json")
    oldcheck=EXP/"P46_mtp_k2_replication/data/structure_backend.sha256"
    for row in oldcheck.read_text().splitlines():
        h,file=row.split(maxsplit=1)
        assert sha(EXP/"P46_mtp_k2_replication"/file)==h,file
    with (HERE/"manifests/operational_inputs.csv").open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(("project_relative_path","bytes","sha256"))
        for f in paths:
            out.writerow((f.relative_to(ROOT),f.stat().st_size,sha(f)))
    for file,value in load("manifests/source_identity.json").items():
        assert sha(Path(file))==value,file
    res={}
    for name,ref in (("mdlm","22cd7e54c2f27c21971297ca6186c26896de8bb8"),
         ("genmol","add09fc83b7255bd09c797e527c0f4b51f5fb7c1"),("bd3lms","1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7")):
        path=HERE/"official_repositories"/name
        commit=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
        assert commit==ref
        res[name]=commit
    dump("manifests/official_commits.json",res)
    return res


def verify_endpoints():
    raw={}
    for case in (HERE/"generation/main").glob("*.json"):
        for label,(rows,times) in load(case).items():
            for r in rows:
                assert r["sample_id"] not in raw
                raw[r["sample_id"]]=r
    states={}
    failures=Counter()
    stages=Counter()
    reasons=Counter()
    for case in (HERE/"reconstruction/main").glob("*.json"):
        for r in load(case):
            sid=r["sample_id"]
            assert sid not in states and sid in raw
            assert r["token_ids"]==raw[sid]["token_ids"]
            states[sid]=r
            if r["full_reconstruction"]:
                pair=(Path(r["evidence_dir"])/r["structure_json"]).resolve()
                assert pair.parent.parent.is_relative_to(HERE/"reconstruction/main")
                assert pair.is_file() and pair.with_suffix(".cif").is_file()
                stages[r["arm"]]+=1
            if not r["reasonable"]:
                failures[(r["arm"],r["status"])]+=1
            if r["status"]=="C2_COMPLETE_REPLAY_FAIL":
                reason=r.get("error_at_replay") or "unknown"
                if reason.startswith("Illegal token"):
                    pos=reason.rsplit(" in ",1)[-1]
                    kinds=f"ILLEGAL_TOKEN_{pos}"
                elif reason.startswith("Illegal EOS"):
                    kinds="COVERAGE_OR_UNFINISHED_EOS"
                elif reason.startswith("Frozen C2 veto"):
                    kinds="C2_PREFIX_VETO"
                else:
                    kinds=reason
                reasons[(r["arm"],kinds)]+=1
    assert sorted(states)==sorted(raw) and len(states)==4020
    def flattened(counter):
        records=[{"arm":a,"reason":r,"count":n} for (a,r),n in sorted(counter.items())]
        return records
    dump("metrics/failure_classification.json",dict(failed=flattened(failures),c2_replay_detail=flattened(reasons)))
    return stages, len(states)


def verify_checkpoint():
    for phase,table in load("metrics/training_progress.json").items():
        for r in table:
            assert sha(HERE/"checkpoints"/r["path"])==r["sha256"],r["path"]
        best=load(f"metrics/best_{phase}.json")
        assert best["loss"]==min(r["val"]["loss"] for r in table)


def gpu_release():
    steps=[]
    for st in ("bench","train","smoke","generate","profile"):
        with (HERE/"metrics"/f"{st}_gpu_lease.tsv").open(newline="") as src:
            r=next(csv.DictReader(src,delimiter="\t"))
        assert r["card"]=="0" and r["exit"]=="0"
        steps.append(r)
    assert len({r["uuid"] for r in steps})==1
    actual=sum(float(r["end_epoch"])-float(r["start_epoch"]) for r in steps)/3600
    assert actual<6
    start=next(x for x in (HERE/"logs/benchmark_and_training.log").read_text().splitlines() if x.startswith('{"pid":'))
    runs={"bench":load("metrics/benchmark.json")["pid"],"train":json.loads(start)["pid"],
          "smoke":int(re.search("'pid': (\\d+)",(HERE/"logs/gpu_smoke.log").read_text())[1]),
          "generate":int(re.search("'pid': (\\d+)",(HERE/"logs/gpu_main.log").read_text())[1]),
          "profile":load("metrics/gpu_active_profile.json")["pid"]}
    for st,pid in runs.items():
        tail=(HERE/"logs"/f"{st}_gpu_release.txt").read_text()
        assert not re.search(rf",\s*{pid}\s*,",tail),st
    return dict(gpu_h=actual,release_all_five=True,physical=0,uuid=steps[0]["uuid"],pids=runs)


def main():
    for f in (HERE/"configs").glob("*.sha256"):
        for row in f.read_text().splitlines():
            sig,file=row.split()
            assert sha(HERE/file)==sig,(f,file)
    res=receipt_inputs()
    count,n=verify_endpoints()
    verify_checkpoint()
    gpu=gpu_release()
    proc=(HERE/"configs/user_protocol.md").read_text()
    manifests=set(re.findall(r"reports/P60_[A-Za-z0-9_]+\.(?:md|csv)",proc.split("必须生成：")[-1]))
    assert len(manifests)==28 and all((HERE/p).is_file() for p in manifests)
    for path in (HERE/"reports").glob("*.md"):
        for target in re.findall(r"\]\(([^\s()]+)\)",path.read_text()):
            if "://" not in target:
                target=target.split("#")[0]
                assert (path.parent/target).exists(),(path,target)
    dump("metrics/delivery_integrity.json",dict(cif_endpoints=count,formal_and_reference=n,gpu=gpu,
                                          required_reports=len(manifests),official_commits=res))
    print("P60 delivery verified, formal and reference",n,"GPU hours",gpu["gpu_h"])


if __name__=="__main__":
    main()
