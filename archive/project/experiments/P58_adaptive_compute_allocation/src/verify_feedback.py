"""Check that archived P39 native B1 class feedback equals paid pairwise matching."""
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import read_history as h
from replay import Candidate, Outcome, schedule


def run_fixtures():
    candidates = {"a":[Candidate(0,"a",.4,1.,.4,1.), Candidate(2,"a",.4,1.,.4,1.)],
                  "b":[Candidate(1,"b",.4,1.,.4,1.)]}
    early = {i:Outcome(1.,True,frozenset({("class","same")})) for i in range(3)}
    later = dict(early, **{}) | {2:Outcome(9.,False,frozenset())}
    before = schedule(candidates,early,2.0,"B5")
    after = schedule(candidates,later,2.0,"B5")
    assert before["selected"] == after["selected"] == [0,1]
    assert before["simulated_launch_order"] == after["simulated_launch_order"]
    assert before["feedback_new"] == 1
    actual = schedule({"a":candidates["a"]},early,.5,"B3")
    assert actual["selected"]==[] and actual["partial"]==[0] and actual["spent"]==.5
    actual = schedule({"a":candidates["a"]},early,2.,"B3")
    assert actual["selected"]==[0,2] and actual["feedback_new"]==1
    for name in ("B0","B1","B2","B3","B4","B5","B6"):
        result=schedule(candidates,early,3.1,name)
        if name=="B2":
            assert result["spent"]<=3.1 and result["groups_unfinished"]==1
        else:
            assert len(result["selected"])==3 and result["spent"]==3.0
    return True


def check_direct_pairs():
    _,native,_,_,split,_,_=h.p39()
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    records=defaultdict(list)
    for group,rs in native.items():
        for r in rs:
            if not r["reasonable"]:
                continue
            path=h.track(Path(r["evidence_dir"])/r["structure_json"])
            s=Structure.from_dict(json.loads(path.read_text()))
            records[s.composition.reduced_formula].append((s,r["sample_id"],r["class_id"],split[group]))
    counts=Counter()
    misses=[]
    direct=[]
    for rows in records.values():
        for (a,aid,cls,sa),(b,bid,clb,sb) in combinations(rows,2):
            yes=matcher.fit(a,b) and matcher.fit(b,a)
            eq=cls==clb
            counts["same_composition_pairs"]+=1
            counts["direct_matches"]+=int(yes)
            counts["archived_class_matches"]+=int(eq)
            if yes:
                direct.append([aid,bid])
            if yes!=eq:
                misses.append(dict(left=aid,right=bid,direct=bool(yes),same_archived_class=eq,
                                   both_heldout=sa==sb=="test"))
    for outcome in misses:
        if outcome["both_heldout"]:
            counts["heldout_disagreements"]+=1
    history = read_historical_input_receipt()
    for k,v in h.INPUTS.items():
        assert k not in history or (history[k]["sha256"],history[k]["provenance"])==v
        history[k]=dict(path=k,sha256=v[0],provenance=v[1])
    h.csv_out("manifests/inputs_and_feedback_sha256.csv",[history[k] for k in sorted(history)])
    h.json_out("data/matcher_feedback_audit.json",dict(fixture_pass=run_fixtures(), counts=counts,
        disagreements=misses, direct_same_composition_edges=direct,
        native_reasonable=sum(map(len,records.values())), train_seed=42,
        scope="full native pool, no structure reconstruction; archived classes remain the preregistered offline evaluator"))
    print(dict(counts),flush=True)


def read_historical_input_receipt():
    import csv
    with (h.HERE/"manifests/inputs_sha256.csv").open() as f:
        return {r["path"]:r for r in csv.DictReader(f)}


if __name__=="__main__":
    check_direct_pairs()
