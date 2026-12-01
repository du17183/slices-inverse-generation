"""Counterpart to selected-token replay: evaluate available alternatives at real prefixes."""
from collections import Counter, defaultdict
import csv
import json
from time import monotonic

from inputs import ROOT,BANK,GRAMMAR,VOCAB,write_csv,write_json
from prefix_parser import Parser
from safe_pruning import masks,rejects_candidate
from reserve_prefix import ReserveState
from prefix_state_machine import TokenSchema

started=monotonic()
labels={i:w for w,i in VOCAB.items()}
native=TokenSchema(VOCAB)
masks_covered={"CYCLE_DEFICIT","JOINT_CYCLE_COVERAGE","AXIS_PATTERN_DEFICIT"}
raw=[json.loads(l) for l in (BANK/"results/baseline/generated_candidates.jsonl").read_text().splitlines()]
hist=[json.loads(l) for l in (BANK/"p16_20261120/results/p16/B_samples/sample_progress.jsonl").read_text().splitlines()]
data={"raw":raw}
for branch in ("Base","Reserve"):
    data[branch]=[r for r in hist if r["arm"]==branch]
tips=[]
out={}
for source,rows in data.items():
    count=Counter()
    by_reason=Counter()
    for row in rows:
        words=[labels[i] for i in row["token_ids"]]
        p=Parser(GRAMMAR,None)
        found=False
        for k,token in enumerate(words):
            if token=="<":
                break
            baseline=masks(p,"A1",check_eos=False)
            if not baseline:
                break
            two=masks(p,"A2",check_eos=False)
            checks=baseline-two
            count["evaluated_states"]+=1
            count["baseline_content_options"]+=len(baseline)
            count["states_with_any_additional_mask"]+=bool(checks)
            new=Counter(rejects_candidate(p,w,"A2") for w in checks)
            by_reason.update(new)
            if masks_covered & new.keys():
                count["states_with_new_graph_certificate"]+=1
                found=True
                for why in masks_covered & new.keys():
                    tips.append({"source":source,"id":row["candidate_id"],"token":k,
                                 "reason":why,"n_alternatives":new[why],"observed_token":token,
                                 "observed_matches_new_certificate":token in checks,
                                 "remaining_tokens":p.state.remaining})
            if token not in baseline:
                break
            p.append(token,known_legal=True)
        count["sequences_with_new_graph_certificate"]+=found
    out[source]={"counts":dict(count),"alternatives_by_reason":dict(by_reason)}
with (ROOT/"comparison/additional_pruning.csv").open() as f:
    index_cases=[r for r in csv.DictReader(f) if r["source"]=="raw" and r["reason"]=="INDEX_COVERAGE"]
raw_counts=Counter()
for x in index_cases:
    p=ReserveState(native)
    words=x["prefix"].split()+[x["proposed"]]
    refusal=None
    for i,token in enumerate(words):
        if token not in p.allowed(415-i):
            refusal=i
            break
        p.accept(token)
    assert refusal is not None
    raw_counts["at_same_token" if refusal==len(words)-1 else "earlier"]+=1
out["old_native_m1_index_cases"]=dict(raw_counts)
out["wall_seconds"]=monotonic()-started
write_json(ROOT/"comparison/archive_full_mask_summary.json",out)
write_csv(ROOT/"comparison/graph_alternatives.csv",tips or [{"source":"none"}])
print(json.dumps(out,indent=2),flush=True)
