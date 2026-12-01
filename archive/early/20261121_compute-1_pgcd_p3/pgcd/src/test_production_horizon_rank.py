"""Construct a native-accepted rank-zero graph near the actual 415-token cap."""
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import os

import numpy as np
from periodic_graph_validator import LABELS, graph_state, parse_text
from prefix_graph_state import TokenGrammar
from common_policy import CommonPolicyPrefix, EndpointPolicy
from slices.core import SLICES

root = Path(os.environ["P3_ROOT"])
bank = Path(os.environ["BANK"])
vocab = json.loads((bank / "upstream/MatterGPT/1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"]
grammar = TokenGrammar(set(vocab))
shifts = {v: k for k, v in LABELS.items()}
offsets = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
coords = [offsets[i % len(offsets)] for i in range(17)]
words = ["Si"] * len(coords)
pairs = list(combinations(range(17), 2))[:132]
for i, j in pairs:
    delta = tuple(b - a for a, b in zip(coords[i], coords[j]))
    words.extend((str(i), str(j), shifts[delta]))
text = " ".join(words)
g = parse_text(text)
ref = graph_state(g.symbols, g.edges)
assert ref["periodic_rank"] == 0 and ref["used_nodes"] == set(range(17))
assert len(words) == 413 and ref["components"] == 1 and ref["homology_rank_unique"] == 116
native = SLICES(relax_model="none")
np.random.seed(2601121)
assert bool(native.check_SLICES(text, strategy=4, dupli_check=True))
cases = {}
for rank in (0, 1, 2, 3):
    # The native True is measured above for the endpoint. Other prefixes do
    # not need the slow checker for this test of content-token membership.
    endpoint = EndpointPolicy(rank, (lambda candidate: candidate == text) if rank == 0 else None)
    prefix = CommonPolicyPrefix(grammar, endpoint, "A2", 415)
    miss = None
    for i, token in enumerate(words):
        if token not in prefix.allowed():
            miss = {"index_zero_based": i, "token": token, "remaining": 415 - i}
            break
        prefix.append(token)
    cases[str(rank)] = {"first_content_rejection": miss,
                        "EOS_allowed": miss is None and "<" in prefix.allowed()}
assert cases["0"]["EOS_allowed"]
assert all(cases[str(rank)]["first_content_rejection"] is not None for rank in (1, 2, 3))
payload = {"fixture": "gauge-consistent K17 subgraph", "content_len": 413, "generation_horizon": 415,
           "exact_periodic_rank": 0, "ordinary_cycle_rank": 116, "native_strict": True,
           "source": text, "sha256": sha256(text.encode()).hexdigest(), "by_floor": cases}
with (root / "audit/production_horizon_counterexample.json").open("x") as f:
    json.dump(payload, f, indent=2)
print(json.dumps(cases, indent=2))
