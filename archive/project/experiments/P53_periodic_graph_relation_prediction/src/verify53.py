"""Cross-check report, event and held-out prediction identities before sealing."""
from collections import Counter
import re

from common53 import DATA, HERE, REPORT, ROOT, digest, dump, load, readlines

def main():
    scheme=DATA/"preregistered.sha256"
    expected_reg=scheme.read_text().split()[0]
    assert digest(REPORT/"P53_preregistered_cpu_gate.md")==expected_reg
    user=(DATA/"protocol.md").read_text()
    names=set(re.findall(r"reports/P53_[a-zA-Z0-9_]+\.(?:md|csv)",user))
    assert len(names)==18,(len(names),sorted(names))
    assert all((HERE/p).is_file() for p in names)
    probes=load(DATA/"probe_results.json")
    p,t=("prefix_state_manifest.jsonl.gz","future_relation_targets.jsonl.gz")
    pairs=Counter()
    inputs=set()
    for x,y in zip(readlines(DATA/p),readlines(DATA/t),strict=True):
        key=x["key"]
        assert key==y["key"] and key not in inputs and set(x).isdisjoint(set(y)-{"key"})
        assert x["phase"]=="edge" and len(x["committed"])==x["event"]
        assert x["split"] in ("train","val")
        inputs.add(key)
        pairs[x["split"]]+=1
    assert sum(pairs.values())==28730
    scores=Counter()
    for r in readlines(DATA/"probe_validation_predictions.jsonl.gz"):
        assert 0<=r["R2"]<=1 and 0<=r["multi"]<=1 and len(r["R1"])==27 and all(0<=x<=1 for x in r["R1"])
        scores[r["arm"]]+=1
    assert len(scores)==6 and set(scores.values())=={probes["corpus"]["val_candidates"]}
    for p,h in load(DATA/"input_sha256.json").items():
        assert digest(ROOT/p)==h,p
    assert (HERE/"logs/prediction_replay.log").read_text().strip()=="matched uncompressed predictions"
    out=dict(status="PASS",request_reports=len(names),prefixes=dict(pairs),held_out_prediction_rows=dict(scores),
       output_root=str(HERE),preregistered_sha=expected_reg)
    dump(DATA/"verification.json",out)
    print(out)

if __name__=="__main__":
    main()
