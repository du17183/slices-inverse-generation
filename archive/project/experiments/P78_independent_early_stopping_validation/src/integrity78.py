"""Verify all result artifacts against the frozen request, model and evaluator identities."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

from common78 import OUT,OLD,P77,arm_manifest,historical_seeds,phase,read,roster,sha

ROOT=None
CFG={}
ROSTER=()
WEIGHT=None


def verify_case(key):
    gen=ROOT/"generation"/key
    data=read(gen/"done.json")
    cfg=CFG[key]
    assert data["count"]==len(ROSTER)
    assert data["kv_max_abs"]<=1.e-4
    assert data["temperature"]==cfg["temperature"]
    if cfg.get("sha256"):
        assert data["weight_sha"]==cfg["sha256"]
    rpath=ROOT/"reconstruction/results"/key
    apath=ROOT/"evaluators/alignn"/key
    targets=[r for b in sorted(gen.glob("block_*.json")) for r in read(b)["records"]]
    assert len(targets)==len(ROSTER)==len(list(rpath.glob("*.json")))==len(list(apath.glob("*.json")))
    status=Counter()
    ids=set()
    eligible=0
    for pos,(raw,expected) in enumerate(zip(targets,ROSTER,strict=True)):
        result=read(rpath/f"{pos:04}.json")
        score=read(apath/f"{pos:04}.json")
        assert raw["candidate_id"]==result["candidate_id"]==expected["candidate_id"]==pos
        assert raw["request_id"]==expected["request_id"]==result["request_id"]
        assert raw["rng_seed"]==expected["rng"]==result["rng_seed"]
        assert raw["condition"]==expected["condition"]==result["condition"]
        assert raw["target_system"]==expected["target_system"]==result["target_system"]
        assert raw["temperature"]==result["temperature"]==cfg["temperature"]
        assert raw["checkpoint_sha"]==result["checkpoint_sha"]==data["weight_sha"]
        ident=raw["sample_id"]
        assert ident==result["sample_id"]==score["sample_id"] and ident not in ids
        assert score["weights_sha"]==WEIGHT
        ids.add(ident)
        status[result["status"]]+=1
        if result["reasonable"]:
            structure=Path(result["evidence_dir"])/result["structure_json"]
            assert structure.is_relative_to(ROOT/"reconstruction")
            assert structure.is_file() and structure.with_suffix(".cif").is_file()
            eligible+=1
    return key,len(ids),eligible,dict(status)


def check(k):
    global ROOT,CFG,ROSTER,WEIGHT
    ROOT=phase(k)
    CFG=arm_manifest(k)
    ROSTER=roster(k)
    WEIGHT=read(ROOT/"evaluators/receipt_78.json")["weights_sha"]
    assert len({r["request_id"] for r in ROSTER})==len(ROSTER)
    group={r["rng"] for r in ROSTER}
    assert len(group)==len(ROSTER)//20
    assert not group&historical_seeds()
    if k=="test":
        before=OUT/"manifests/P78_checkpoint_selection.json"
        after=OUT/"manifests/test_requests.json"
        assert after.stat().st_mtime_ns>=before.stat().st_mtime_ns
        assert not group&{r["rng"] for r in roster("dev")}
        assert not {r["request_id"] for r in ROSTER}&{r["request_id"] for r in roster("dev")}
    assert sha(OLD/"SHA256SUMS")=="a3a394ab036316567502d5792e43c081d8d919038a25b827e6a42a1e4483c5ea"
    assert sha(P77/"SHA256SUMS")=="b16e3a90c9a82c4eaf36e4b681be48164acf086d7300816d0f58bd8ec4d28487"
    with ProcessPoolExecutor(max_workers=8) as p:
        results=list(p.map(verify_case,CFG))
    for row in results:
        print(*row,flush=True)
    print("PASS",k,sum(r[1] for r in results),"request identities and files",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("dev","test"))
    check(p.parse_args().panel)
