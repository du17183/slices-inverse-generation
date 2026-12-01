"""Locate the first prospective rule block in old draws without resampling."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from periodic_graph_validator import LABELS,ZERO,edge_key
from prefix_state_machine import PrefixState,TokenSchema


def reason(st,w):
    if w=="<":
        return "premature_END_in_edge_or_prefix" if st.phase!="edge_start" else "premature_END_before_graph"
    if st.phase in ("elements","edge_start","edge_end") and w.isdecimal() and int(w)>=len(st.node_types):
        return "index_out_of_range"
    if st.phase=="translation" and w in LABELS:
        v=LABELS[w]
        if st.i==st.j and v==ZERO:
            return "zero_self_edge"
        if edge_key(st.i,st.j,v) in st.edge_keys:
            return "duplicate_physical_edge"
    return "token_type_prefix_or_budget"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    vocab=json.loads((a.baseline/"formal_train/model/eform_bandgap_vocab.json").read_text())["stoi"]
    token={i:w for w,i in vocab.items()}
    schema=TokenSchema(vocab)
    rows=[]
    for line in (a.baseline/"generated_candidates.jsonl").read_text().splitlines():
        sample=json.loads(line)
        state=PrefixState(schema)
        record={"candidate_id":sample["candidate_id"],"first_block_reason":None}
        for step,i in enumerate(sample["token_ids"]):
            w=token[i]
            if state.phase=="ended" and w!="<":
                record.update(first_block_reason="token_after_legal_END",phase=state.phase,step=step,token=w)
                break
            if w not in state.allowed(415-step):
                record.update(first_block_reason=reason(state,w),phase=state.phase,step=step,token=w)
                break
            state.accept(w)
        rows.append(record)
    with (a.out/"first_rule_interception_replay.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,["candidate_id","first_block_reason","phase","step","token"])
        w.writeheader()
        w.writerows(rows)
    print(Counter(r["first_block_reason"] or "no_block" for r in rows))


if __name__=="__main__":
    main()
