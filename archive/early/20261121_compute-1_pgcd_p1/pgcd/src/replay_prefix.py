"""Run the independent official-parse and integer-rank prefix safety gate."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os
import random

from slices.core import SLICES
from periodic_graph_validator import graph_state, parse_text, ELEMENTS, LABELS
from prefix_graph_state import PrefixState, TokenGrammar, VoltageGraph
from pymatgen.core import Composition

ROOT = Path(os.environ["ROOT"])
UPSTREAM = Path(os.environ["UPSTREAM"]) / "MatterGPT"
OUT = ROOT / "pgcd/results"
OFFICIAL = SLICES(relax_model="none")
VOCAB = set(json.loads((UPSTREAM/"1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"])
SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")
GRAMMAR = TokenGrammar(VOCAB)
HORIZON = 415


def native_graph(line):
    graph = parse_text(line)
    n = len(graph.symbols)
    assert all(0 <= u < n and 0 <= v < n for u,v,_ in graph.edges), "endpoint out of range"
    stats = graph_state(graph.symbols, graph.edges, compute_index=False)
    OFFICIAL.from_SLICES(line, strategy=4, fix_duplicate_edge=False)
    assert graph.symbols == list(OFFICIAL.atom_symbols) and graph.space_group == OFFICIAL.space_group_num, "raw parser identity"
    edges = [(int(a),int(b),tuple(map(int,d))) for (a,b),d in zip(OFFICIAL.edge_indices,OFFICIAL.to_jimages,strict=True)]
    assert graph.edges == edges, "edge direction or label discrepancy"
    strict = OFFICIAL.check_SLICES(line, strategy=4, dupli_check=True)
    repaired = OFFICIAL.check_SLICES(line, strategy=4, dupli_check=False)
    return graph, stats, strict, repaired


def replay(line, rank, connected, metrics):
    words = line.split()
    first_failure = {}
    states = {level: PrefixState(GRAMMAR, level, rank, connected) for level in range(1,6)}
    if len(words) < HORIZON:
        words.append("<")
    for i, word in enumerate(words):
        for level in tuple(states):
            s = states[level]
            metrics[level]["tokens_checked"] += 1
            if word not in s.allowed(HORIZON-i):
                first_failure[level] = {"index": i, "token": word, "phase": s.phase,
                                        "components": s.graph.components, "rank": s.graph.rank,
                                        "n": len(s.nodes), "covered": len(s.graph.used)}
                del states[level]
            else:
                s.append(word)
    for level, s in states.items():
        if not (s.ended or s.complete()):
            first_failure[level] = {"index": len(words), "phase": s.phase, "error": "terminal graph incomplete"}
    return first_failure


def check_incremental(test_graphs):
    rng = random.Random(742201)
    checks = Counter()
    for graph in test_graphs:
        for reverse in (False, True):
            incremental = VoltageGraph()
            for atom in graph.symbols:
                incremental.atom()
            order = graph.edges[:]
            rng.shuffle(order)
            if reverse:
                order = [(j,i,tuple(-x for x in v)) for i,j,v in order]
            for k, (i,j,v) in enumerate(order, start=1):
                incremental.edge(i,j,v)
                ref = graph_state(graph.symbols,order[:k],compute_index=False)
                assert (incremental.rank, incremental.components, incremental.used, incremental.keys) == (
                    ref["periodic_rank"],ref["components"],ref["used_nodes"],ref["edge_keys"])
                checks["real_edge_prefix_crosschecks"] += 1
    rng = random.Random(484)
    # Small adversarial examples: exact legal continuation must never fall below the lower bound.
    for _ in range(1000):
        n = rng.randrange(1,8)
        pairs = [(rng.randrange(n),rng.randrange(n),tuple(rng.randint(-1,1) for i in range(3))) for _ in range(rng.randrange(2,35))]
        g = VoltageGraph()
        for _node in range(n):
            g.atom()
        final = graph_state(["Si"]*n,pairs,compute_index=False)
        connected = final["components"] == 1
        if len(final["used_nodes"]) != n:
            continue
        for index, edge in enumerate(pairs):
            needed = g.lower_bound(final["periodic_rank"],connected)
            assert needed <= len(pairs)-index
            assert g.lower_bound(final["periodic_rank"],connected,edge) <= len(pairs)-index-1
            g.edge(*edge)
            checks["tested_lower_bounds"] += 2
    return dict(checks)


def main():
    datasets = {}
    report = {}
    for split in ("train","val"):
        file = UPSTREAM / f"0_dataset/{split}_data.csv"
        with file.open() as stream:
            datasets[split] = [r for r in csv.DictReader(stream)]
        stats = defaultdict(Counter)
        for i,row in enumerate(datasets[split],start=2):
            txt = row["SLICES"].strip()
            row.update(text=txt, source_line=i)
            try:
                g, details, strict, repaired = native_graph(txt)
                row.update(g=g, details=details, strict=bool(strict), repaired=bool(repaired),
                           vocab_miss=sorted(set(txt.split())-VOCAB), n_tokens=len(txt.split()))
                stats["all_rank"][details["periodic_rank"]]+=1
                stats["all_components"][details["components"]]+=1
                stats["raw_native_valid"][int(strict)]+=1
                stats["canonical_native_valid"][int(repaired)]+=1
                if strict:
                    stats["strict_rank"][details["periodic_rank"]]+=1
                    stats["strict_components"][details["components"]]+=1
                    stats[f'rank_{row["crystal_system"]}'][details["periodic_rank"]]+=1
            except Exception as error:
                row.update(strict=False, parse_error=f"{type(error).__name__}: {error}")
                stats["parse_or_crosscheck_failure"]["n"]+=1
        report[split] = {"rows":len(datasets[split]),"distribution":stats}
    train = [r for r in datasets["train"] if r["strict"]]
    assert train
    rank = min(r["details"]["periodic_rank"] for r in train)
    connected = set(r["details"]["components"] for r in train) == {1}
    checked = check_incremental([r["g"] for r in train[::17]]+[r["g"] for r in datasets["val"][::13] if r["strict"]])
    with (OUT/"prefix_rows.jsonl").open("x") as f:
        for split,rows in datasets.items():
            metrics = {i:Counter() for i in range(1,6)}
            for row in rows:
                base = {k:row.get(k) for k in ("source_line","crystal_system","strict","repaired","vocab_miss","n_tokens","parse_error")}
                vals = row.get("details",{})
                base.update(split=split, rank=vals.get("periodic_rank"),components=vals.get("components"),
                            duplicates=vals.get("duplicate_edges"))
                if row["strict"] and not row["vocab_miss"] and row["n_tokens"] <= HORIZON:
                    failures = replay(row["text"],rank,connected,metrics)
                    for level in metrics:
                        metrics[level]["sequences"] += 1
                        metrics[level]["failures"] += level in failures
                    base["replay_failures"] = failures
                f.write(json.dumps(base)+"\n")
            report[split].update(
                coverable=sum(r["strict"] and not r["vocab_miss"] and r["n_tokens"] <= HORIZON for r in rows),
                out_of_vocab=sum(r["strict"] and bool(r["vocab_miss"]) for r in rows),
                over_length=sum(r["strict"] and r["n_tokens"] > HORIZON for r in rows),
                replay=metrics)
    report.update(min_train_rank=rank,train_connected_assumption=connected,checks=checked,
                  gate=all(report[s]["replay"][i]["failures"]==0 for s in datasets for i in range(1,6)))
    with (OUT/"prefix_gate.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
