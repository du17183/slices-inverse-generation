"""Align native SLICES records, causal token queries, and the frozen C2 policy."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from constraints import Grammar, State
from io28 import ROOT, P26, P27, STOI, VOCAB, WINDOW, BOS, EOS

HERE = Path(__file__).resolve().parents[1]
DESIGN = json.loads((HERE / "config/design.json").read_text())
ROLE = {1: "U", 2: "V", 3: "tau"}
INVERT = str.maketrans("+-", "-+")


def parse(tokens, grammar):
    """Independent split of Strategy-4 tokens. Preserve orientation and duplicates."""
    start = next(i for i, word in enumerate(tokens) if word in grammar.elements)
    stop = next(i for i in range(start, len(tokens)) if tokens[i] in grammar.indices)
    atoms = tokens[start:stop]
    suffix = tokens[stop:]
    if len(suffix) % 3 or not suffix:
        raise ValueError("incomplete or empty edge event suffix")
    edges = []
    for u, v, label in zip(suffix[::3], suffix[1::3], suffix[2::3], strict=True):
        if label not in grammar.labels or max(int(u), int(v)) >= len(atoms):
            raise ValueError("invalid edge label or endpoint")
        edges.append((int(u), int(v), label))
    return tokens[:start], atoms, edges


def serialize(header, atoms, edges):
    return header + atoms + [word for u, v, label in edges for word in (str(u), str(v), label)]


def native_records(grammar, tokens, normalize=False):
    grammar.parser.from_SLICES(" ".join(tokens), strategy=4, fix_duplicate_edge=normalize)
    return list(grammar.parser.atom_symbols), [
        (int(u), int(v), "".join("-o+"[int(component) + 1] for component in image))
        for (u, v), image in zip(grammar.parser.edge_indices, grammar.parser.to_jimages, strict=True)
    ]


def state_query(state, remaining):
    words = state.allowed(remaining, 2)
    if state.phase in ("atoms", "edge") and words.intersection(state.g.indices):
        route = 1
    else:
        route = {"second": 2, "image": 3}.get(state.phase, 0)
    return route, sorted(STOI[w] for w in words)


def extract(row, grammar):
    tokens = row["SLICES"].split(" ")
    if any(not w or w not in STOI or w in (">", "<") for w in tokens):
        raise ValueError("frozen training tokenization mismatch")
    header, atoms, edges = parse(tokens, grammar)
    if serialize(header, atoms, edges) != tokens or native_records(grammar, tokens) != (atoms, edges):
        raise ValueError("token or oriented native edge round-trip failed")
    state = State(grammar)
    features = []
    start = len(header) + len(atoms)
    # Prefix position p+1 contains a node declaration whose target position is p.
    positions = list(range(len(header) + 1, start + 1))
    for t, word in enumerate(tokens + ["<"]):
        route, allowed = state_query(state, WINDOW - t)
        gold_role = (t - start) % 3 + 1 if start <= t < len(tokens) else 0
        edge_id = (t - start) // 3 if gold_role else -1
        u, v = -1, -1
        if route in (2, 3):
            u = state.u
        if route == 3:
            v = state.v
        token = STOI[word]
        if token not in allowed or gold_role and route != gold_role:
            raise ValueError(f"C2 target unsupported at {t}, {state.phase}, {word}")
        prefix = dict(phase=state.phase, header=state.header, n=state.n,
                      coverage_bits=sum(1 << i for i in state.covered),
                      completed_edges=len(state.keys) + state.duplicates, u=u, v=v)
        token_type = (ROLE[gold_role] if gold_role else "EOS" if word == "<"
                      else "node" if len(header) <= t < start else "header")
        event_id = (f"edge:{edge_id}" if gold_role else
                    f"node:{t-len(header)}" if token_type == "node" else token_type + f":{t}")
        features.append(dict(pos=t, id=token, token_type=token_type, event_id=event_id,
                             node_id=int(word) if gold_role in (1, 2)
                             else t-len(header) if token_type == "node" else None,
                             edge_id=edge_id, role=gold_role, route=route, candidates=allowed,
                             label=word if gold_role == 3 else None, prefix=prefix,
                             completion=start+3*edge_id+2 if gold_role else t))
        state.append(word)
    return dict(group=row["Group_ID"], structure=row["Structure_ID"], system=row["Crystal_System"],
                energy=float(row["Energy"]), cif_sha256=row["CIF_SHA256"],
                raw=row["SLICES"], node_positions=positions, edges=edges, features=features)


def read_records(split):
    with gzip.open(HERE / "data" / f"{split}.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    state = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def main():
    grammar = Grammar(STOI)
    p26 = P26 / "reports/P26_dataset_A_manifest.csv"
    # Use P26's split registry only to attest Train/Val identity and guard the sealed Test.
    with p26.open() as stream:
        registry = {r["Group_ID"]: (r["Split"].lower(), r["CIF_SHA256"])
                    for r in csv.DictReader(stream)}
    tallies, failures, seen = {}, [], set()
    checked_reversals = 0
    for split in ("train", "val"):
        src = P27 / "data_manifest" / f"A_{split}.csv"
        with src.open() as stream:
            inputs = list(csv.DictReader(stream))
        output = HERE / "data" / f"{split}.jsonl.gz"
        stats = Counter()
        with gzip.open(output, "xt") as stream:
            for row in inputs:
                gid = row["Group_ID"]
                try:
                    if gid in seen or registry[gid] != (split, row["CIF_SHA256"]):
                        raise ValueError(f"P26 Group_ID, SHA or split disagrees: {registry.get(gid)}")
                    seen.add(gid)
                    item = extract(row, grammar)
                    if checked_reversals < 24:
                        header, atoms, edges = parse(item["raw"].split(" "), grammar)
                        j = next((i for i, (u, v, _) in enumerate(edges) if u != v), None)
                        if j is not None:
                            u, v, tau = edges[j]
                            changed = edges.copy()
                            changed[j] = (v, u, tau.translate(INVERT))
                            flipped = serialize(header, atoms, changed)
                            if native_records(grammar, flipped) != (atoms, changed):
                                raise ValueError("orientation-specific native parse mismatch")
                            if native_records(grammar, flipped, True) != native_records(
                                    grammar, serialize(header, atoms, edges), True):
                                raise ValueError("native undirected edge reversal mismatch")
                            checked_reversals += 1
                    stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
                    stats.update(sequences=1, tokens=len(item["features"]), nodes=len(item["node_positions"]),
                                 edges=len(item["edges"]), self_edges=sum(u == v for u,v,_ in item["edges"]),
                                 multidigit_endpoints=sum((u >= 10)+(v >= 10) for u,v,_ in item["edges"]),
                                 duplicate_records=len(item["edges"])-len(set(item["edges"])))
                except Exception as exc:
                    failures.append({"split":split, "group":gid, "error":str(exc)})
                    if len(failures) <= 8:
                        print(failures[-1], flush=True)
        tallies[split] = dict(stats, expected=len(inputs), path=str(src.relative_to(ROOT)),
                              sha256=digest(src))
    meta = dict(tallies=tallies, failures=failures, native_reversals=checked_reversals,
                vocabulary=list(VOCAB), width=WINDOW, node_token_ids=sorted(
                    (STOI[w] for w in grammar.indices), key=lambda i:int(VOCAB[i])),
                periodic_token_ids=sorted(STOI[w] for w in grammar.labels), p26_sha=digest(p26),
                design_sha=digest(HERE / "config/design.json"), test_groups_used=0)
    (HERE / "data/mapping_receipt.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps({k:v for k,v in meta.items() if k not in ("vocabulary","failures")}), flush=True)
    if failures or checked_reversals != 24:
        raise SystemExit(f"BLOCKED: {len(failures)} sequences failed; {checked_reversals} reversals")


if __name__ == "__main__":
    main()
