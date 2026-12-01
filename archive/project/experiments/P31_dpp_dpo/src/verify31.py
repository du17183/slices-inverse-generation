"""Check archives, fixed candidate membership, and the data gate prior to packaging."""
from pathlib import Path
import subprocess

from io31 import DATA,D,HERE,archive_member,dump,read,rows
from preference31 import all_sources


def main():
    subprocess.run(["sha256sum","--quiet","-c","config/preregistered.sha256"],cwd=HERE,check=True)
    subprocess.run(["sha256sum","--quiet","-c","external/source_archives.sha256"],cwd=HERE,check=True)
    pool_file=read(DATA/"pool_manifest.json")
    pools={x["pool_sha"]:x for x in pool_file}
    summary=read(DATA/"dpp_summary.json")
    checked=0
    for r in read(DATA/"selection_manifest.json"):
        pool=pools[r["pool"]]
        assert pool["decoder"]=="C2"
        assert r["k"]<=pool["eligible"]
        allowed=set(pool["candidate_ids"])
        assert len(allowed)==len(pool["candidate_ids"])
        assert set(r["methods"])=={"D0","D1","D2","D3","D4","D5","D6_Q0","D6_Q1"}
        for variant in r["methods"].values():
            for draws in variant:
                assert len(set(draws))==r["k"] and all(i in allowed for i in draws)
                checked+=1
    index={x["preference_id"]:x for x in all_sources()}
    pairs=read(DATA/"pairs_scored.json")
    status=read(DATA/"preference_gate.json")
    composition=set()
    for z in pairs:
        a,b=[index[z[p+"_id"]] for p in ("winner","loser")]
        assert a["pref_weight"]==b["pref_weight"]==z["checkpoint"]
        assert a["raw_condition_key"]==b["raw_condition_key"] and a["arm"]==b["arm"]=="C2"
        assert a["body_identity"] and b["body_identity"]
        assert a["reasonable"] and not b["reasonable"]
        assert all(r["first_eos_latest"]+1==l for r,l in ((a,z["winner_length"]),(b,z["loser_length"])))
        assert abs(z["winner_length"]-z["loser_length"])<=D["preference_audit"]["max_length_span_tokens"]
        assert z["winner_formula"]!=z["loser_formula"]
        for k in ("winner_formula","loser_formula"):
            assert z[k] not in composition
            composition.add(z[k])
    assert len(pairs)==status["pair_count"] and len(index)==status["total_requests"]
    assert summary["result"]=="STOP" and not status["passed"]
    assert not (DATA/"pilot_batch_manifest.json").exists()
    assert len(list((HERE/"reports").iterdir()))==13
    dump(DATA/"integrity.json",dict(passed=True,all_pool_draws=checked,pool_registry=len(pools),
              gate_fail_expected=True,historical_source_checks=True,verifiable_pairs=len(pairs),
              zero_new_gpu=True,view_composition_disjoint=True))
    print("P31 INTEGRITY PASS",checked,"selected sets,",len(pairs),"paired samples",flush=True)

if __name__=="__main__":
    main()
