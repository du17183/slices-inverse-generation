"""Restore historical token traces and test the immutable closure-bound implementation."""
import json
from pathlib import Path

from prefix_state_machine import PrefixState,TokenSchema
from reserve_prefix import ReserveState
from sample_p16 import historical_traces

r=Path(__file__).resolve().parents[1]
p=r.parent/"p15_20261120/results/p15"
path=p/"rule_comparison_gpu/generation/rule_constrained_generation.jsonl"
v=json.loads((p/"clean_baseline_gpu/clean_vocab.json").read_text())["stoi"]
names={i:w for w,i in v.items()}
schema=TokenSchema(v)
records=[]
for row in historical_traces(path):
    st=PrefixState(schema)
    alt=ReserveState(schema)
    trace=[]
    limiter=None
    first_block=None
    for i,w in enumerate(map(names.get,row["token_ids"])):
        remain=415-i
        base=st.allowed(remain)
        if w not in base:
            first_block={"index_zero_based":i,"phase":st.phase,"remaining":remain,"token":w}
            break
        if limiter is None:
            now=alt.allowed(remain)
            if w not in now:
                limiter={"index_zero_based":i,"phase":alt.phase,"remaining":remain,"token":w,
                         "allowed_after_reserve":sorted(now),"uncovered":sorted(set(range(len(alt.node_types)))-alt.used_nodes)}
            else:
                alt.accept(w)
        st.accept(w)
        trace.append({"step":i,"token":w,"remaining_before":remain,"phase_after":st.phase,
                      "edges_after":len(st.edges),"uncovered_after":sorted(set(range(len(st.node_types)))-st.used_nodes)})
    record={"candidate_id":row["candidate_id"],"max_tokens":415,"model_steps_stored":len(row["token_ids"]),
            "nonpad_tokens":sum(names[x]!="<" for x in row["token_ids"]),"token_ids":row["token_ids"],
            "eos_position_zero_based":None,"first_PAD_zero_based":next((i for i,x in enumerate(row["token_ids"]) if names[x]=="<"),None),
            "nodes":st.node_types,"covered":sorted(st.used_nodes),"uncovered":sorted(set(range(len(st.node_types)))-st.used_nodes),
            "n_edges":len(st.edges),"periodic_rank":st.periodic_rank,"status":row["status"],
            "remaining_before_failed_action":first_block["remaining"] if first_block else 0,
            "first_rejected_action":first_block,"first_reserve_intervention":limiter,"trace":trace}
    assert len(record["uncovered"])==1 and limiter is not None
    records.append(record)
with (r/"results/p16/budget_failure_traces.json").open("x") as f:
    json.dump(records,f,indent=2)
print(*(str({k:v for k,v in v.items() if k not in ("trace","token_ids","nodes","covered")}) for v in records),sep="\n")
