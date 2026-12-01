"""Check cross-split matches with the sealed P10 graph equivalence implementation."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

from pymatgen.core import Element

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
P26 = ROOT / "experiments/P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
P10 = ROOT.parent / "experiments/20261121_compute-1_mattergpt_p10/src"
sys.path.insert(0, str(P10))
from voltage_graph import Graph, equivalent


def parse(text):
    tokens = text.split()
    start = next(i for i, token in enumerate(tokens) if Element.is_valid_symbol(token))
    end = next(i for i in range(start + 1, len(tokens)) if tokens[i].isdecimal())
    values = tokens[end:]
    if not values or len(values) % 3:
        raise ValueError("Incomplete strategy-4 edge list")
    signs = {"-": -1, "o": 0, "+": 1}
    edges = [(int(x), int(y), tuple(signs[s] for s in image)) for x, y, image in zip(
        values[::3], values[1::3], values[2::3], strict=True
    )]
    return Graph.from_edges(tokens[start:end], edges)


def main():
    rows = list(csv.DictReader(P26.open()))
    buckets = defaultdict(list)
    counts = Counter()
    errors, pairs = [], []
    for row in rows:
        try:
            graph = parse(row["SLICES"])
            buckets[graph.bucket].append((row, graph))
            counts["parsed:"+row["Split"]] += 1
        except (ValueError, KeyError, StopIteration) as error:
            errors.append(dict(group=row["Group_ID"], split=row["Split"], error=repr(error)))
    for bucket in buckets.values():
        for (a, u), (b, v) in combinations(bucket, 2):
            if a["Split"] == b["Split"]:
                continue
            result = equivalent(u, v)
            counts[result.verdict] += 1
            pairs.append(dict(left=a["Group_ID"], right=b["Group_ID"], left_split=a["Split"],
                right_split=b["Split"], verdict=result.verdict, maps=result.node_maps, candidates=result.candidates))
    with (OUT / "data_audit/e2_cross_split_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("left","right","left_split","right_split","verdict","maps","candidates"))
        writer.writeheader()
        writer.writerows(pairs)
    result = dict(total=len(rows), counts=counts, comparisons=len(pairs), parse_failures=errors, scope=
        "Fixed quotient cell, color, integral translation switching and GL(3,Z). Not a supercell equivalence test.")
    (OUT / "data_audit/e2_split.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
