"""Read back the scientific archive and verify input identity and stats alignment."""
import re

import numpy as np

from common55 import ARMS,DATA,DECODERS,HERE,ROOT,SEEDS,dump,iterrows,load,sha
from masks55 import SCHEMA
from stat55 import IDX

def main():
    expected=(DATA/"prereg.sha256").read_text().split()[0]
    assert sha(HERE/"reports/P55_preregistered_analysis.md")==expected
    scope=load(DATA/"decision.json")
    assert scope["preregistered_sha256"]==expected and scope["gpu_hours"]==0
    expected_files=set(re.findall(r"reports/P55_[\w]+\.(?:md|csv)",(DATA/"protocol.md").read_text()))
    assert len(expected_files)==19 and all((HERE/x).is_file() for x in expected_files)
    before=load(DATA/"input_sha256.json")
    for rel,digest in before.items():
        assert sha(ROOT/rel)==digest,rel
    valid={}
    requests=0
    for seed in SEEDS:
        locks=load(DATA/f"forward_{seed}.json")
        assert locks["physical_gpu"] is None and locks["gpu_hours"]==0
        count={f"{a}:{d}":0 for a in ARMS for d in DECODERS}
        for r in iterrows(DATA/f"request_metrics_{seed}.jsonl.gz"):
            count[f"{r['arm']}:{r['dec']}"]+=1
        assert set(count.values())=={500}
        requests+=sum(count.values())
        report=load(DATA/f"teacher_{seed}.json")
        with np.load(DATA/f"crystal_bootstrap_seed_{seed}.npz",allow_pickle=False) as f:
            assert len(f["group"])==238 and len(f["bootstrap"])==len(f["signflip"])==5000
            delta=f["ah"].sum()/f["bh"].sum()-f["al"].sum()/f["bl"].sum()
            assert abs(delta-report["primary"]["delta"])<1e-12
            assert np.quantile(f["bootstrap"],[.025,.975]).tolist()==report["primary"]["ci"]
        for part in ("A_train","A_val","rollout"):
            name=f"rollout_{seed}" if part=="rollout" else part
            with np.load(DATA/f"{name}_masks.npz",allow_pickle=False) as f:
                n=f["offsets"][-1]
                state=f["positions"]
                assert state.shape==(n,len(SCHEMA))
            with np.load(DATA/f"metrics_{seed}_{part}.npz",allow_pickle=False) as f:
                for a in ARMS:
                    assert f[a+"_nll"].shape==(n,) and np.isfinite(f[a+"_nll"]).all()
                    assert np.all((f[a+"_r"]>=0)&(f[a+"_r"]<=1))
                future=f["M3_H2_nll"]
                assert np.array_equal(np.isfinite(future),state[:,IDX["future"]]>=0)
        valid[seed]=dict(cells=count,validation_positions=report["strata"]["all"]["positions"],groups=238)
    header=load(DATA/"npy_header_repair.json") if (DATA/"npy_header_repair.json").exists() else []
    for r in header:
        assert sha(DATA/r["path"])==r["repaired_sha256"],r["path"]
    assert requests==6000
    dump(DATA/"verification.json",dict(status="PASS",input_hash_matches=len(before),requested_reports=len(expected_files),
        historical_requests=requests,original_preregistered_sha=expected,trained=False,generated=False,gpu_hours=0,
        forward_logits_archived=len(list(DATA.glob("*logits.npy"))),logits_metadata_only_repairs=len(header),by_seed=valid))
    print("verified",len(before),len(expected_files),requests,flush=True)

if __name__=="__main__":
    main()
