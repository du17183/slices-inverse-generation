"""Exact integer cycle voltages on an independent spanning forest."""
from collections import deque


def add(u, v):
    return tuple(a + b for a, b in zip(u, v, strict=True))


def neg(v):
    return tuple(-a for a in v)


def cross(u, v):
    a, b, c = u
    x, y, z = v
    return b*z-c*y, c*x-a*z, a*y-b*x


def rank(vectors):
    basis = []
    normal = None
    for vector in vectors:
        if vector == (0, 0, 0):
            continue
        if not basis:
            basis.append(vector)
        elif normal is None:
            candidate = cross(basis[0], vector)
            if candidate != (0, 0, 0):
                normal = candidate
                basis.append(vector)
        elif sum(a*b for a, b in zip(vector, normal, strict=True)):
            return 3
    return len(basis)


def edge_key(u, v, shift):
    return min((u, v, shift), (v, u, neg(shift)))


def analyze(n, input_edges):
    """Deduplicate physical bonds then compute fundamental cycles per component."""
    edges = sorted({edge_key(int(u), int(v), tuple(map(int, shift))) for u, v, shift in input_edges})
    neighbors = [[] for _ in range(n)]
    for i, (u, v, shift) in enumerate(edges):
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError("edge endpoint outside vertex set")
        neighbors[u].append((v, shift, i))
        neighbors[v].append((u, neg(shift), i))
    visited = {}
    component_id = {}
    vertices = []
    tree = set()
    for origin in range(n):
        if origin in visited:
            continue
        cid = len(vertices)
        visited[origin] = (0, 0, 0)
        component_id[origin] = cid
        queue = deque([origin])
        nodes = []
        while queue:
            vertex = queue.popleft()
            nodes.append(vertex)
            for other, voltage, eid in neighbors[vertex]:
                if other not in visited:
                    visited[other] = add(visited[vertex], voltage)
                    component_id[other] = cid
                    tree.add(eid)
                    queue.append(other)
        vertices.append(sorted(nodes))
    cycles = [[] for _ in vertices]
    counts = [0 for _ in vertices]
    for i, (u, v, voltage) in enumerate(edges):
        cid = component_id[u]
        counts[cid] += 1
        if i not in tree:
            cycles[cid].append(add(add(visited[u], voltage), neg(visited[v])))
    components = [{"nodes": nodes, "n_nodes": len(nodes), "n_edges": m, "cycle_count": len(c),
                   "nonzero_fundamental_cycles": sum(x != (0, 0, 0) for x in c),
                   "rank": rank(c), "cycle_vectors": c}
                  for nodes, m, c in zip(vertices, counts, cycles, strict=True)]
    assert all(c["cycle_count"] == c["n_edges"] - c["n_nodes"] + 1 for c in components)
    return {"edge_count": len(edges), "duplicates_removed": len(input_edges)-len(edges),
            "n_components": len(components), "components": components,
            "rank_global": rank(v for c in cycles for v in c),
            "rank_max_component": max((c["rank"] for c in components), default=0),
            "coverage": sum(bool(adj) for adj in neighbors)}
