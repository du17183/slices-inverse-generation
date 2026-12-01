"""Read-only experiment identities and periodic geometric measurements."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from pymatgen.core import Structure

from p19_common import gkeys, jdump, save, sha, store
from p20_common import direct_graph, graph_of, read, rows
from periodic_graph_validator import Graph, edge_key, graph_state, parse_text
from perturb_assets import aligned_graph, structure

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
OUT = ROOT / "results/p21"
P20 = PARENT / "p20_20261120/results/p20"
P19 = PARENT / "p19_20261120/results/p19"
P18 = PARENT / "p18_20261120/results/p18"


@lru_cache
def manifest():
    data = read(P19 / "perturbation_manifest.json")
    index = {row["unit"]: row for row in data}
    assert len(index) == len(data) == 304
    return index


@lru_cache
def old_hashes():
    index = {}
    for line in (P18.parents[1] / "FILES_SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        index[name.strip().removeprefix("./")] = digest
    return index


def native_fit(cid):
    path = P18 / "fixed" / cid / "native_fit.json"
    assert sha(path) == old_hashes()[str(path.relative_to(P18.parents[1]))]
    return read(path)


def graph_from_edges(symbols, edges):
    return Graph(list(symbols), [(int(i), int(j), tuple(map(int, t))) for i, j, t in edges])


def slot_keys(g):
    return tuple(sorted(gkeys(g)))


def degree(g):
    deg = Counter()
    for i, j, _ in slot_keys(g):
        deg.update((i, j))
    return [deg[i] for i in range(len(g.symbols))]


def vectors(edges, x, lattice):
    if not len(edges):
        return np.empty((0,3))
    i = np.array([a for a, _, _ in edges])
    j = np.array([b for _, b, _ in edges])
    n = np.array([v for _, _, v in edges])
    return (x[j] - x[i] + n) @ lattice


def neighbors(s, r):
    """One copy of each periodic image pair, including nontrivial self images."""
    i, j, n, d = s.get_neighbor_list(r, exclude_self=True)
    found = {}
    for a, b, v, value in zip(i, j, n, d, strict=True):
        v = tuple(map(int,v))
        if a != b or v != (0,0,0):
            found[edge_key(int(a), int(b), v)] = float(value)
    return found


def primitive_status(g):
    info = graph_state(g.symbols, list(slot_keys(g)))
    return info["periodic_rank"], info["lattice_index"], info["components"]


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]
