"""Boundary checks for safe budget masking on real vocabulary."""
import json
from pathlib import Path

from prefix_state_machine import TokenSchema
from reserve_prefix import ReserveState

r=Path(__file__).resolve().parents[1]
v=json.loads((r.parent/"p15_20261120/results/p15/clean_baseline_gpu/clean_vocab.json").read_text())["stoi"]
s=TokenSchema(v)
q=ReserveState(s)
for word in "Na Cl 0".split():
    assert word in q.allowed(20)
    q.accept(word)
assert q.allowed(2)=={"1"}, q.allowed(2)
# The one remaining edge can cover two untouched vertices simultaneously.
q.accept("1")
assert "ooo" in q.allowed(1)
q=ReserveState(s)
for word in "Na Cl Na Cl 0 1 ooo".split():
    q.accept(word)
assert not q.allowed(3)
# Two slots require joining two different components at each committed edge.
a=q.allowed(6)
assert {"0","1","2","3"}<=a
q.accept("2")
assert "3" in q.allowed(5)
assert "2" not in q.allowed(5)
q.accept("3"); q.accept("ooo")
assert q.allowed(3)=={"0","1","2","3"}
q.accept("1")
assert q.allowed(2)=={"2","3"}
print("PASS simultaneous two-uncovered closure, cannot leave a disconnected component, native translations preserved")
