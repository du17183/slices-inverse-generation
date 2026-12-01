"""Targeted cases showing which invariant is active."""
import json

from inputs import ROOT,GRAMMAR,write_json
from prefix_parser import Parser,Terminator
from reachability import pair_open
from safe_pruning import rejects_candidate,masks
from prefix_state import edge_key

term=Terminator()
cases=[]


def check(name,prefix,proposed,horizon,expected,arm="A2"):
    p=Parser(GRAMMAR,term,horizon)
    for token in prefix.split():
        p.append(token)
    lexical=proposed in p.content_candidates()
    a1=rejects_candidate(p,proposed,"A1") if lexical else None
    actual=rejects_candidate(p,proposed,arm) if lexical else "SHARED_GRAMMAR"
    assert actual==expected,(name,actual,expected)
    cases.append(dict(name=name,prefix=prefix,horizon=horizon,proposed=proposed,
                      grammar_admitted=lexical,M1_certificate=a1,RAPG_certificate=actual,
                      can_EOS=p.can_finish(),phase=p.state.phase,ordinary_cycles=p.state.cycles))
    return p


check("too few future cycles","","Si",7,"CYCLE_DEFICIT")
check("coverage and cycles cannot be attained together","Si Si Si","Si",13,"JOINT_CYCLE_COVERAGE")
k4="Si Si Si Si 0 1 ooo 0 2 ooo 0 3 ooo 1 2 ooo 1 3 ooo 2 3"
check("two future masks needed",k4,"ooo",25,"AXIS_PATTERN_DEFICIT")
check("no reference for atom index 20"," ".join(["Si"]*20),"Si",415,"INDEX_COVERAGE")
check("index will not become available after edge block","Si 0","1",9,"SHARED_GRAMMAR")
check("translation cannot fit at cap","Si 0 0 +oo","0",6,"SHARED_GRAMMAR")
check("partial translation word","Si 0 0","+o",8,"SHARED_GRAMMAR")
check("partial edge EOS","Si 0","<",8,"SHARED_GRAMMAR")
check("reversed duplicated edge","Si Si 0 1 +oo 1 0","-oo",415,"SHARED_GRAMMAR")
keys={}
for word,shift in GRAMMAR.labels.items():
    keys.setdefault(edge_key(0,0,shift),word)
saturated="Si"+"".join(" 0 0 "+word for word in keys.values())
p=check("all physical self-loop labels are exhausted",saturated,"0",415,"ALL_SECOND_ENDPOINTS_EXHAUSTED")
assert p.can_finish() and "<" in masks(p,"A2")
p=Parser(GRAMMAR,term,10)
for word in "Si 0 0 +oo 0 0 o+o 0 0 oo+".split():
    assert word in masks(p,"A3")
    p.append(word)
assert p.state.remaining==0 and p.can_finish() and not masks(p,"A3")
try:
    p.append("<")
except ValueError:
    pass
else:
    raise AssertionError("EOS/PAD cannot be appended beyond exact cap")
write_json(ROOT/"replay/challenge_cases.json",cases)
print(len(cases),"targeted cases passed")
