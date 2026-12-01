"""Use frozen PGCD/M1 rule classes to check termination differences without a model."""
import csv
import json
import os
from pathlib import Path

from slices.core import SLICES
from periodic_graph_validator import graph_state, parse_text
from prefix_graph_state import TokenGrammar, PrefixState
from prefix_state_machine import TokenSchema
from reserve_prefix import ReserveState

bank=Path("@DIAGNOSTIC_ROOT@")
up=bank/"upstream/MatterGPT"
v=json.loads((up/"1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"]
old=TokenSchema(v)
new=TokenGrammar(set(v))
official=SLICES(relax_model="none")


def one(text):
    graph=parse_text(text)
    s=graph_state(graph.symbols,graph.edges)
    old_m1=ReserveState(old)
    pgcd=PrefixState(new,5,3,False)
    issues={}
    for i,word in enumerate(text.split()):
        remaining=415-i
        for arm,state,append in (("M1-Reserve",old_m1,old_m1.accept),("PGCD B5",pgcd,pgcd.append)):
            if arm in issues:
                continue
            if word not in state.allowed(remaining):
                issues[arm]={"token":word,"index":i,"remaining":remaining,"phase":state.phase}
            else:
                append(word)
    remaining=415-len(text.split())
    return {"token_count":len(text.split()),"source_rank":s["periodic_rank"],"source_components":s["components"],
            "source_lattice_index":s["lattice_index"],"native_strict":bool(official.check_SLICES(text,4,dupli_check=True)),
            "M1_prefix_errors":issues.get("M1-Reserve"),"PGCD_prefix_errors":issues.get("PGCD B5"),
            "M1_eos_allowed":"<" in old_m1.allowed(remaining),"PGCD_eos_allowed":"<" in pgcd.allowed(remaining)}


with (up/"0_dataset/train_data.csv").open() as f:
    train=list(csv.DictReader(f))
text=train[278]["SLICES"].strip()  # header is line 1
both=one(text)
assert both["native_strict"] and both["source_components"]==2 and both["source_rank"]==3
assert both["PGCD_eos_allowed"] and not both["M1_eos_allowed"]
synthetic=one("Si 0 0 ++o 0 0 +-o 0 0 oo+")
assert synthetic["source_rank"]==3 and synthetic["source_lattice_index"]==2
assert synthetic["PGCD_eos_allowed"] and not synthetic["M1_eos_allowed"]
with open("pgcd/results/m1_scope_controls.json","x") as f:
    json.dump({"TRAIN_CSV_LINE_280":both,"SYNTHETIC_FULL_RANK_INDEX_2":synthetic,
               "models_called":0,"GPU_used":False},f,indent=2)
