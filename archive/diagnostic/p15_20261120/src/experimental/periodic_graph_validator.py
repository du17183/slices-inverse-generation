"""Validate integer-voltage SLICES graphs independently of the native embedding heuristic."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import product

from pymatgen.core import Element
from slices.utils_wyckoff import get_space_group_num_from_letter_enc
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

ZERO = (0, 0, 0)
LABEL_VALUES = {"-": -1, "o": 0, "+": 1}
LABELS = {"".join(c): tuple(LABEL_VALUES[x] for x in c)
          for c in product(LABEL_VALUES, repeat=3)}


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


def sub(a, b):
    return add(a, neg(b))


def cross(a, b):
    i, j, k = a
    x, y, z = b
    return j*z-k*y, k*x-i*z, i*y-j*x


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def integer_rank(vectors):
    basis = []
    for v in vectors:
        if v == ZERO:
            continue
        if not basis:
            basis.append(v)
        elif len(basis) == 1 and cross(basis[0], v) != ZERO:
            basis.append(v)
        elif len(basis) == 2 and dot(cross(*basis), v):
            return 3
    return len(basis)


@dataclass
class Graph:
    symbols: list
    edges: list
    space_group: int | None = None


def parse_text(text):
    tokens = text.strip().split(" ")
    start = next((i for i, x in enumerate(tokens) if x in ELEMENTS), None)
    if start is None:
        raise ValueError("missing element block")
    sg = get_space_group_num_from_letter_enc("".join(tokens[:start])) if start else None
    end = start
    while end < len(tokens) and tokens[end] in ELEMENTS:
        end += 1
    symbols, tail = tokens[start:end], tokens[end:]
    if not tail or len(tail) % 3:
        raise ValueError("missing or partial edge triple")
    edges = []
    for i, j, label in zip(tail[::3], tail[1::3], tail[2::3], strict=True):
        if not i.isascii() or not j.isascii() or not i.isdecimal() or not j.isdecimal():
            raise ValueError("nondecimal edge index")
        if label not in LABELS:
            raise ValueError("invalid translation token")
        edges.append((int(i), int(j), LABELS[label]))
    return Graph(symbols, edges, sg)


ELEMENTS = frozenset(el.symbol for el in Element)


def edge_key(i, j, shift):
    return min((i, j, shift), (j, i, neg(shift)))


def duplicate_types(edges):
    """Separate identical directed repeats from reverse-only additions to a physical class."""
    by_key = defaultdict(Counter)
    for i, j, v in edges:
        by_key[edge_key(i, j, v)][i, j, v] += 1
    exact = sum(sum(c - 1 for c in x.values()) for x in by_key.values())
    reverse = sum(len(x) - 1 for x in by_key.values())
    pair = Counter((i, j) for i, j, _ in by_key)
    return exact, reverse, sum(v > 1 for v in pair.values())


def graph_state(symbols, edges, compute_index=True):
    n = len(symbols)
    graph = [[] for _ in symbols]
    keys = set()
    used = set()
    axis = set()
    zero = 0
    for i, j, v in edges:
        if not 0 <= i < n or not 0 <= j < n:
            raise IndexError(f"{i},{j} out of {n} nodes")
        key = edge_key(i, j, v)
        keys.add(key)
        used.update((i, j))
        axis.update(k for k, x in enumerate(v) if x)
        zero += i == j and v == ZERO
        graph[i].append((j, v))
        graph[j].append((i, neg(v)))
    offsets = {}
    comps = 0
    winding = set()
    for node in range(n):
        if node in offsets:
            continue
        comps += 1
        offsets[node] = ZERO
        queue = deque([node])
        while queue:
            u = queue.popleft()
            for v, shift in graph[u]:
                next_offset = add(offsets[u], shift)
                if v not in offsets:
                    offsets[v] = next_offset
                    queue.append(v)
                else:
                    cycle = sub(next_offset, offsets[v])
                    if cycle != ZERO:
                        winding.add(min(cycle, neg(cycle)))
    rank = integer_rank(winding)
    index = None
    if compute_index and rank == 3:
        basis = hermite_normal_form(Matrix(sorted(winding)).T)
        index = abs(int(basis.det()))
    return {
        "used_nodes": used, "components": comps, "duplicate_edges": len(edges)-len(keys),
        "homology_rank_raw": len(edges)-n+comps, "homology_rank_unique": len(keys)-n+comps,
        "direct_axes": len(axis), "periodic_rank": rank, "lattice_index": index,
        "zero_translation_self_edges": zero, "edge_keys": keys,
    }


def validate(graph):
    failed_index = any(not (0 <= i < len(graph.symbols) and 0 <= j < len(graph.symbols))
                       for i, j, _ in graph.edges)
    if failed_index:
        return {"index_valid": False, "audited_graph_valid": False}
    st = graph_state(graph.symbols, graph.edges)
    result = {k:v for k,v in st.items() if k not in ("used_nodes","edge_keys")}
    coverage = len(st["used_nodes"]) == len(graph.symbols)
    connected = st["components"] == 1
    rank = st["periodic_rank"] == 3
    duplicate = st["duplicate_edges"] == 0
    zero = st["zero_translation_self_edges"] == 0
    lattice_ready = st["lattice_index"] == 1
    result.update(index_valid=True, node_coverage_valid=coverage, connectivity_valid=connected,
                  duplicate_edge_valid=duplicate, periodic_rank_valid=rank, zero_self_valid=zero,
                  primitive_lift_connected=connected and lattice_ready,
                  audited_graph_valid=coverage and connected and rank and zero and lattice_ready,
                  n_nodes=len(graph.symbols), n_edges=len(graph.edges))
    return result
