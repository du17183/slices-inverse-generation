"""Enforce P104's edge-order-only treatment and the frozen C2 vocabulary."""
from collections import Counter, defaultdict, deque
from functools import lru_cache

from common104 import *
from equivalence_validator import parse, slot_bijection, raw_fingerprint
from constraints import Grammar
from mask30 import Prefix, Masks

TOKENS = load(asset(100, "manifests/vocabulary.json"))
assert len(TOKENS) == 183 and set(TOKENS.values()) == set(range(183))
VOCAB = {i: word for word, i in TOKENS.items()}
BOS, EOS = TOKENS[">"], TOKENS["<"]
GRAMMAR = Grammar(TOKENS)
C2 = Masks(GRAMMAR)

def text(ids):
    assert ids[0] == BOS and ids[-1] == EOS
    assert not {BOS, EOS}.intersection(ids[1:-1])
    return " ".join(VOCAB[i] for i in ids[1:-1])

@lru_cache(maxsize=16000)
def syntax(value):
    words = value.split()
    if len(words) > 414 or not words or not set(words).issubset(TOKENS) or {">", "<"}.intersection(words):
        return "VOCAB_OR_WINDOW"
    p = Prefix(GRAMMAR)
    for i, word in enumerate((*words, "<")):
        if TOKENS[word] not in C2.allowed_ids(p, 415-i):
            return f"C2_REJECT_{i}"
        p.append(word)
    return "PASS" if p.phase == "ended" else "NO_EOS"

def verify(original, alternative):
    a, b = parse(original), parse(alternative)
    if a is None or b is None:
        return {"parser_result": "FAIL", "level2_result": "UNVERIFIED", "type": "PARSER_REJECT"}
    matched = dict(parser_result="PASS", level2_result="UNVERIFIED", type="NOT_EDGE_ORDER_ONLY")
    aw, bw = original.split(), alternative.split()
    if a.elements != b.elements or a.space_group != b.space_group or len(a.edges) != len(b.edges):
        return matched
    if not a.edges or aw[:-3*len(a.edges)] != bw[:-3*len(b.edges)] or Counter(a.edges) != Counter(b.edges):
        return matched
    p = tuple(range(len(a.elements)))
    target_slots = defaultdict(deque)
    for j, edge in enumerate(b.edges):
        target_slots[edge].append(j)
    slots = [(target_slots[edge].popleft(), 1) for edge in a.edges]
    assert all(not remaining for remaining in target_slots.values())
    assert len(aw) == len(bw) and Counter(aw) == Counter(bw)
    cert = dict(graph_sha256=raw_fingerprint(a), alternative_graph_sha256=raw_fingerprint(b),
                table="identity node map, identity chart, exact ordered edge tuples including multiplicity")
    return dict(parser_result="PASS", level2_result="CERTIFIED",
                type="ORIGINAL" if original == alternative else "EDGE_EVENT_PERMUTATION",
                certificate=cert, token_length=len(aw)+1,
                token_frequency_hash=th(canonical(Counter([*aw,"<"]))), node_mapping=p, edge_mapping=slots,
                c2=syntax(alternative))

def rejected_families():
    clean = rows(asset(103, "reports/P103_geometry_readonly_recheck.csv"))
    conflict = {r["group"] for r in clean if r["comparison"]=="quarantined_direct_pair"}
    receipt = rows(asset(29, "data/all_geometry_pair_flags.csv"))
    assert len(receipt) == 11 and {r["group"] for r in receipt} == conflict
    known_test = {r["structure_id"] for r in rows(asset(103, "manifests/P103_equivalent_view_manifest.csv"))
                  if "P26_TEST_ENDPOINT_MATCH" in r["historical_exclusion"]}
    assert len(conflict)==3 and known_test
    return conflict, known_test
