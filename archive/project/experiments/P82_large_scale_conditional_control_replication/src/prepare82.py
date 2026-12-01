"""Revalidate the P81 identities and seal all new training data orders."""
from collections import Counter
import shutil

from core82 import *


def main():
    receipt=read(P81/"manifests/integrity_receipt.json")
    assert receipt["status"]=="PASS" and receipt["data"]["eligible"]==24522
    old=read(P81/"manifests/P81_nested_splits.json")
    assert not set(SEEDS)&{45042}
    for line in (P81/"manifests/data_freeze.sha256").read_text().splitlines():
        h,f=line.split("  ",1)
        assert sha(P81/f)==h,f
    rel=("manifests/P81_supervised_data_manifest.csv","manifests/P81_nested_splits.json",
         "manifests/common_reference.json","manifests/composition_ridge_identity.json")
    for f in rel:
        shutil.copyfile(P81/f,OUT/f)
        assert sha(P81/f)==sha(OUT/f)
    small,large=({r["group"] for r in rows(n)} for n in (1847,20000))
    assert small<large
    val={q["group"] for q in read(P79/"manifests/validation_rows.json")}
    assert not large&val
    checks={}
    for size in (1847,20000):
        q=rows(size)
        assert {r["group"] for r in q}==set(old["profiles"][str(size)]["groups"])
        z=np.array([r["energy"] for r in q],float)
        assert np.isfinite(z).all()
        support={t:int(sum(abs(z-t)<=.35)) for t in TARGETS}
        assert min(support.values())>=100
        checks[size]=dict(support=support,energy_q=np.quantile(z,[0,.25,.5,.75,1]).tolist(),
                          token_q=np.quantile([len(r["ids"])-1 for r in q],[0,.25,.5,.75,1]).tolist(),
                          node_q=np.quantile([r["nodes"] for r in q],[0,.25,.5,.75,1]).tolist(),
                          crystal_systems=Counter(r["system"] for r in q),rows_sha=sha(P81/"manifests"/f"D{size}_rows.json"))
        for seed in SEEDS:
            balance(size,seed)
            tape(size,seed)
    dump(OUT/"manifests/data_and_targets.json",dict(P81_source_sha256=sha(P81/"manifests/data_freeze.sha256"),
        common_reference_sha256=sha(OUT/"manifests/common_reference.json"),profiles=checks,
        targets=TARGETS,swap=SWAP,half_width=.35,train_seeds=SEEDS,P81_train_seed=45042,
        target_support_floor=100,common_reference_n=24500,primary_n=TEST_N,cross_condition_pairs_n=MULTI_N,dev_n=DEV_N,
        n_validation_groups=len(val)))
    paths=[*(OUT/f for f in rel),OUT/"manifests/data_and_targets.json",*(OUT/"manifests").glob("D*_seed*"),OUT/"configs/authorization.json"]
    seal(OUT/"manifests/data_freeze.sha256",sorted(paths))
    print(checks,flush=True)

if __name__=="__main__":
    main()
