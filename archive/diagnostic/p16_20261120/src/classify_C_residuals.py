"""Attribute C's residual graph issues using raw tokens and stable gate receipts."""
from collections import Counter
import csv
import json
from pathlib import Path

from prefix_state_machine import PrefixState,TokenSchema
from periodic_graph_validator import graph_state
from reserve_prefix import ReserveState

r=Path(__file__).resolve().parents[1]/"results/p16"
v=json.loads((r/"C_train/seed_43/clean_vocab.json").read_text())["itos"]
annotated=json.loads((r/"C_eval/annotated.json").read_text())
schema=TokenSchema(v.values())
records=[]
for row in annotated:
    if row["arm"]!="Base" or (row.get("audited_graph_valid") is True and row["patched_graph_valid"]):
        continue
    st=PrefixState(schema)
    alt=ReserveState(schema)
    first_delta=None
    broke=None
    for k,t in enumerate(row["token_ids"]):
        word=v[str(t)]
        if word not in st.allowed(415-k):
            broke=k
            break
        if first_delta is None:
            choices=alt.allowed(415-k)
            if word not in choices:
                first_delta=(k,len(choices))
            else:
                alt.accept(word)
        st.accept(word)
    uncovered=len(st.node_types)-len(st.used_nodes)
    stinfo=graph_state(st.node_types,st.edges) if st.node_types else {}
    if row["status"] in ("RULE_DEAD_END","BUDGET_INCOMPLETE"):
        why="budget_uncovered" if uncovered else "budget_other"
    elif row["official_graph_valid"] and not row["patched_graph_valid"]:
        why="native_basis_guard"
    else:
        why="other_gate"
    records.append(dict(candidate_id=row["candidate_id"],train_seed=row["train_seed"],status=row["status"],reason=why,
                        first_disallowed=broke,uncovered=uncovered,n_nodes=len(st.node_types),edge_count=len(st.edges),
                        components=stinfo.get("components"),integer_winding_rank=stinfo.get("periodic_rank"),
                        audited_graph=row.get("audited_graph_valid"),reserve_first_restriction=first_delta[0] if first_delta else None,
                        reserve_restriction_has_alternatives=bool(first_delta and first_delta[1])))
with (r/"C_eval/residuals.csv").open("x",newline="") as f:
    columns=list(dict.fromkeys(k for rec in records for k in rec)) or ["candidate_id"]
    w=csv.DictWriter(f,columns)
    w.writeheader();w.writerows(records)
data={seed:dict(Counter(q["reason"] for q in records if q["train_seed"]==seed)) for seed in (43,44,45)}
(r/"C_eval/residuals.json").write_text(json.dumps(data,indent=2))
print(data)
