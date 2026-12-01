"""Apply rules to existing generated token streams; no counterfactual generation."""
from collections import Counter
from pathlib import Path
import json

from inputs import ROOT,BANK,VOCAB,GRAMMAR,write_csv,write_json
from prefix_parser import Parser
from safe_pruning import rejects_candidate

vocab={i:w for w,i in VOCAB.items()}
raw_path=BANK/"results/baseline/generated_candidates.jsonl"
p16_path=BANK/"p16_20261120/results/p16/B_samples/sample_progress.jsonl"
datasets={"raw":[json.loads(l) for l in raw_path.read_text().splitlines()]}
older=[json.loads(l) for l in p16_path.read_text().splitlines()]
for arm in ("Base","Reserve"):
    datasets[arm]=[x for x in older if x["arm"]==arm]
assert all(len(rows)==1000 for rows in datasets.values())
data=[]
examples=[]
summary={}
for arm,rows in datasets.items():
    counters=Counter()
    branches=Counter()
    for x in rows:
        words0=[vocab[i] for i in x["token_ids"]]
        if "<" in words0:
            words=words0[:words0.index("<")]
        else:
            words=words0
        record_seq=" ".join(words)
        if arm=="raw":
            assert record_seq==x["SLICES_to_first_pad"].strip()
        p=Parser(GRAMMAR,None)
        first1=None
        first2=None
        first_while_m1_alive=None
        stopped=None
        per_sequence=Counter()
        for k,w in enumerate(words):
            prev_m1=first1
            if w not in p.content_candidates():
                stopped=(k,w,p.state.phase)
                break
            one=rejects_candidate(p,w,"A1")
            two=rejects_candidate(p,w,"A2")
            if one and first1 is None:
                first1=(k,one)
            if two and first2 is None:
                first2=(k,two)
            per_sequence["evaluated_common_grammar_proposals"]+=1
            per_sequence["both"]+=bool(one and two)
            per_sequence["m1_only"]+=bool(one and not two)
            per_sequence["rapg_only"]+=bool(two and not one)
            per_sequence["m1_not_rejecting_local"]+=not one
            if prev_m1 is None and not one:
                per_sequence["m1_viable_stream_proposals"]+=1
                per_sequence["rapg_only_while_m1_alive"]+=bool(two)
                if two and first_while_m1_alive is None:
                    s=p.state
                    first_while_m1_alive=k
                    remaining_after_observed_reject=max(0,len(words)+(len(words)<len(words0))-k-1)
                    branches[two]+=1
                    examples.append(dict(source=arm,id=x["candidate_id"],first_token_index=k,
                        reason=two,phase=s.phase,remaining_before_token=s.remaining,
                        n_atoms=len(s.nodes),E=len(s.edges),cycle_dim=s.cycles,uncovered=len(s.nodes)-len(s.covered),
                        proposed=w,prefix=" ".join(s.words),
                        historical_content_tokens=len(words),
                        optimistic_lane_only_avoided_steps=remaining_after_observed_reject))
            p.append(w,known_legal=True)
        counters.update(per_sequence)
        counters["grammar_first_rejected_sequences"]+=stopped is not None
        counters["any_m1_mask"]=counters.get("any_m1_mask",0)+int(first1 is not None)
        counters["any_rapg_mask"]=counters.get("any_rapg_mask",0)+int(first2 is not None)
        counters["first_RAPG_beyond_M1_sequences"]+=first_while_m1_alive is not None
        data.append(dict(source=arm,id=x["candidate_id"],batch=x.get("batch_index",x.get("group")),
                         native_status=x.get("status","fixed-window raw"),content_tokens=len(words),
                         common_grammar_first=json.dumps(stopped),m1_first=json.dumps(first1),rapg_first=json.dumps(first2),
                         rapg_first_while_m1_alive=first_while_m1_alive,**per_sequence))
    summary[arm]={"n":len(rows),"counts":dict(counters),"first_only_rapg_reasons":dict(branches)}
write_csv(ROOT/"comparison/M1_RAPG_comparison.csv",data)
write_csv(ROOT/"comparison/additional_pruning.csv",examples or [{"reason":"none"}])
write_json(ROOT/"comparison/archive_summary.json",summary)
print(json.dumps(summary,indent=2))
