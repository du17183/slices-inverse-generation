"""Replay targeted cases and cross-check P2 against the independent periodic graph implementation."""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
import csv
import hashlib
import json
import os
import random

from pymatgen.core import Lattice, Structure
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form
from slices.core import SLICES
from periodic_graph_validator import LABELS, ZERO, edge_key, graph_state, neg, parse_text
from prefix_graph_state import TokenGrammar
from prefix_state_machine import TokenSchema
from reserve_prefix import ReserveState
from common_policy import CommonPolicyPrefix, EndpointPolicy, FACTORS

ROOT = Path(os.environ["ROOT"])
P1 = Path(os.environ["P1"])
UP = Path(os.environ["BANK"]) / "upstream/MatterGPT"
HORIZON = 415
VOCAB = json.loads((UP / "1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"]
GRAMMAR = TokenGrammar(set(VOCAB))
OLD_GRAMMAR = TokenSchema(VOCAB)
NATIVE = SLICES(relax_model="none")
LABEL_BY_SHIFT = {v: k for k, v in LABELS.items()}
COUNTS = Counter()
results = []
failures = []


@lru_cache(maxsize=8192)
def native_check(text):
    return bool(NATIVE.check_SLICES(text, strategy=4, dupli_check=True))


def encode(atoms, edges, header=()):
    words = list(header) + list(atoms)
    for i, j, delta in edges:
        words.extend((str(i), str(j), LABEL_BY_SHIFT[delta]))
    return " ".join(words)


def check(test, ok, context):
    COUNTS[test] += 1
    if not ok:
        failures.append({"test": test, "context": context})


def replay(case, words, endpoint, horizon, expected, bucket, details=None):
    record = {"id": case, "bucket": bucket, "content_len": len(words), "horizon": horizon,
              "text_sha256": hashlib.sha256(" ".join(words).encode()).hexdigest(),
              "native_rank3_contract": endpoint.native_check is not None and endpoint.minimum_rank == 3,
              "arms": {}}
    if details:
        record.update(details)
    arm_values = []
    for arm in FACTORS:
        state = CommonPolicyPrefix(GRAMMAR, endpoint, arm, horizon)
        blocked = None
        for pos, word in enumerate(words):
            COUNTS["prefix_tokens_checked"] += 1
            allowed = state.allowed()
            # On attainable prefixes, compare EOS against the independent graph.
            if state.state.phase == "end_or_edge":
                ref = graph_state(state.state.nodes, state.state.edges, compute_index=False)
                rank = ref["periodic_rank"]
                check("independent_prefix_graph",
                      (state.state.graph.rank, state.state.graph.components, state.state.graph.used,
                       state.state.graph.keys) == (rank, ref["components"], ref["used_nodes"], ref["edge_keys"]),
                      (case, arm, pos))
                eos_ref = rank >= endpoint.minimum_rank and len(ref["used_nodes"]) == len(state.state.nodes)
                if eos_ref and endpoint.native_check is not None:
                    eos_ref = native_check(" ".join(state.words))
                check("independent_prefix_eos", ("<" in allowed) == eos_ref, (case, arm, pos))
            if word not in allowed:
                blocked = {"position": pos, "token": word, "phase": state.state.phase}
                break
            state.append(word)
        accepted = False
        eos_mode = "none"
        if blocked is None:
            if len(words) == horizon:
                accepted = state.accepted_at_length_cap()
                eos_mode = "cap"
            else:
                accepted = "<" in state.allowed()
                eos_mode = "eos"
                if accepted:
                    state.append("<")
                    check("closed_has_no_tokens", not state.allowed(), (case, arm))
            if state.state.edges:
                ref = graph_state(state.state.nodes, state.state.edges)
                if ref["periodic_rank"] == 3:
                    basis = hermite_normal_form(Matrix(state.state.graph.cycles).T)
                    check("independent_index", abs(int(basis.det())) == ref["lattice_index"], (case, arm))
        record["arms"][arm] = {"accepted": accepted, "first_block": blocked, "terminal_mode": eos_mode}
        check("expected_endpoint", accepted == expected, (case, arm, expected, blocked))
        arm_values.append(accepted)
    check("four_arm_terminal_agreement", len(set(arm_values)) == 1, case)
    results.append(record)


def native_m1(text):
    state = ReserveState(OLD_GRAMMAR)
    for i, word in enumerate(text.split()):
        if word not in state.allowed(HORIZON - i):
            return {"accepted": False, "first_block": i}
        state.accept(word)
    return {"accepted": "<" in state.allowed(HORIZON - len(text.split())), "first_block": None}


def pick_real():
    refs = [json.loads(line) for line in (P1 / "pgcd/results/prefix_rows.jsonl").read_text().splitlines()]
    eligible = [r for r in refs if r["strict"] and not r["vocab_miss"] and r["n_tokens"] <= HORIZON]
    picked = {}

    def add(row, group):
        key = row["split"], row["source_line"]
        picked.setdefault(key, set()).add(group)

    for system in sorted({r["crystal_system"] for r in eligible}):
        for split in ("train", "val"):
            rows = [r for r in eligible if r["crystal_system"] == system and r["split"] == split]
            for r in sorted(rows, key=lambda r: (-r["n_tokens"], r["source_line"]))[:2]:
                add(r, "long_by_system_" + str(system))
            for r in sorted(rows, key=lambda r: (r["n_tokens"], r["source_line"]))[:1]:
                add(r, "short_by_system_" + str(system))
    for row in eligible:
        if row["components"] == 2:
            add(row, "all_known_two_component")
    for split in ("train", "val"):
        for r in sorted((r for r in eligible if r["split"] == split),
                        key=lambda r: (-r["n_tokens"], r["source_line"]))[:8]:
            add(r, "global_length_tail")
    sources = {}
    for split in ("train", "val"):
        with (UP / f"0_dataset/{split}_data.csv").open() as f:
            sources[split] = list(csv.DictReader(f))
    for split, line in sorted(picked):
        row = sources[split][line - 2]
        text = row["SLICES"].strip()
        graph = parse_text(text)
        stats = graph_state(graph.symbols, graph.edges)
        NATIVE.from_SLICES(text, strategy=4, fix_duplicate_edge=False)
        native_edges = [(int(i), int(j), tuple(map(int, v)))
                        for (i, j), v in zip(NATIVE.edge_indices, NATIVE.to_jimages, strict=True)]
        check("real_native_parse_identity",
              graph.edges == native_edges and graph.symbols == list(NATIVE.atom_symbols)
              and graph.space_group == NATIVE.space_group_num, (split, line))
        check("official_strict_real", native_check(text), (split, line))
        degree = Counter(node for i, j, _ in graph.edges for node in (i, j))
        details = {"split": split, "source_line": line, "crystal_system": row["crystal_system"],
                   "sg_in_text": graph.space_group, "pick_groups": sorted(picked[(split, line)]),
                   "rank": stats["periodic_rank"], "components": stats["components"],
                   "max_quotient_degree": max(degree.values()), "lattice_index": stats["lattice_index"],
                   "native_m1": native_m1(text)}
        replay(f"{split}:{line}", text.split(), EndpointPolicy(3, native_check), HORIZON, True,
               "real_v402", details)
        # Dense audit includes a tight budget containing exactly the observed content.
        if stats["components"] == 2 or "global_length_tail" in picked[(split, line)]:
            replay(f"{split}:{line}:exact_content_budget", text.split(), EndpointPolicy(3, native_check),
                   len(text.split()), True, "real_tight_budget", details)
    return eligible


def periodic_geometry(rank):
    # Ideal chain, layer and cubic lattice in a 3-D cell, with vacuum in inactive axes.
    lattice = Lattice.orthorhombic(*(3 if i < rank else 18 for i in range(3)))
    crystal = Structure(lattice, ["Si"], [[0, 0, 0]])
    u, v, shifts, _ = crystal.get_neighbor_list(3.05, exclude_self=True)
    edges = sorted({edge_key(int(i), int(j), tuple(map(int, shift))) for i, j, shift in zip(u, v, shifts)})
    return encode(["Si"], edges)


def dense(n, length):
    initial = {(0, 0, (-1, 0, 0)), (0, 0, (0, -1, 0)), (0, 0, (0, 0, -1))}
    initial.update((i, i + 1, ZERO) for i in range(n - 1))
    choices = {edge_key(i, j, shift) for i, j in combinations_with_replacement(range(n), 2)
               for shift in LABELS.values() if i != j or shift != ZERO}
    required = (length - n) // 3
    edges = sorted(initial) + sorted(choices - initial)[:required - len(initial)]
    text = encode(["Si"] * n, edges)
    check("dense_fixture_length", len(text.split()) == length, (n, length))
    return text


def run():
    eligible = pick_real()
    for rank in (1, 2, 3):
        text = periodic_geometry(rank)
        g = parse_text(text)
        stats = graph_state(g.symbols, g.edges)
        check("geometry_fixture_rank", stats["periodic_rank"] == rank, rank)
        check("low_dim_excluded_from_native_domain", native_check(text) == (rank == 3), rank)
        replay(f"geometric_rank{rank}", text.split(), EndpointPolicy(rank), len(text.split()), True,
               "geometry_fixture", {"native_official_accepts": native_check(text), "rank": rank})

    for length, nodes in ((414, 6), (415, 4)):
        text = dense(nodes, length)
        replay(f"dense_{length}", text.split(), EndpointPolicy(3), 415, True, "dense_graph")
        replay(f"dense_{length}_partial", text.split()[:-1], EndpointPolicy(3), length - 1,
               False, "invalid_boundary")
    valid = "Si Si 0 1 ooo 0 1 -oo 0 1 o-o 0 1 oo-"
    reverse = encode(["Si", "Si"], [(j, i, neg(v)) for i, j, v in parse_text(valid).edges])
    shifted_labels = "Si 0 0 ++o 0 0 +-o 0 0 oo+"
    for case, text, rank, valid_flag in (
        ("parallel_edges", valid, 3, True),
        ("parallel_edges_reversed", reverse, 3, True),
        ("index2_graph_only", shifted_labels, 3, True),
        ("reverse_duplicate", valid + " 1 0 ooo", 3, False),
        ("self_reversal_duplicate", "Si 0 0 -oo 0 0 o-o 0 0 oo- 0 0 +oo", 3, False),
        ("rank2_given_3", periodic_geometry(2), 3, False),
        ("isolated_site_at_eos", "Si Ge 0 0 -oo 0 0 o-o 0 0 oo-", 3, False),
        ("out_of_range", "Si 0 2 -oo 0 0 o-o 0 0 oo-", 3, False),
        ("early_EOS", "<", 3, False),
    ):
        replay(case, text.split(), EndpointPolicy(rank), 415, valid_flag, "adversarial")

    rng = random.Random(2601121)
    for i in range(75):
        n, rank = rng.randrange(2, 8), 1 + i % 3
        directions = [shift for shift in LABELS.values() if all(x == 0 for x in shift[rank:])]
        components = 1 + i % 2
        groups = [list(range(j, n, components)) for j in range(components)]
        edges = {edge_key(0, 0, tuple(-int(k == j) for k in range(3))) for j in range(rank)}
        for group in groups:
            edges.update(edge_key(u, v, ZERO) for u, v in zip(group, group[1:]))
            edges.add(edge_key(group[0], group[0], (-1, 0, 0)))
            for _ in range(rng.randrange(0, 12)):
                u, v, shift = rng.choice(group), rng.choice(group), rng.choice(directions)
                if u != v or shift != ZERO:
                    edges.add(edge_key(u, v, shift))
        ordered = sorted(edges)
        rng.shuffle(ordered)
        ordered = [(v, u, neg(shift)) if rng.randrange(2) else (u, v, shift) for u, v, shift in ordered]
        words = encode(["Si"] * n, ordered).split()
        stats = graph_state(["Si"] * n, ordered)
        check("random_fixture_properties",
              stats["periodic_rank"] == rank and stats["components"] == components, i)
        replay(f"random_{i:02d}", words, EndpointPolicy(rank), len(words), True, "random_tight",
               {"rank": rank, "components": components})
    return eligible


if __name__ == "__main__":
    eligible = run()
    out = ROOT / "results"
    with (out / "prefix_cases.jsonl").open("x") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "P1_metadata_rows_eligible": len(eligible),
        "P2_cases": dict(Counter(r["bucket"] for r in results)),
        "P2_real_source_max_content_length": max(r["content_len"] for r in results if r["bucket"] == "real_v402"),
        "P2_real_max_quotient_degree": max(r["max_quotient_degree"] for r in results if r["bucket"] == "real_v402"),
        "arm_checks": dict(COUNTS), "failures": failures, "models_called": 0, "gpu_used": False,
    }
    with (out / "prefix_summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(1)
