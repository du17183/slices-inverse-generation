import json
import os
import random
from pathlib import Path
from collections import Counter

from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form
from exact_rank import analyze, edge_key, neg
from prefix_graph_state import VoltageGraph

root = Path(os.environ["P4"])
rng = random.Random(2601121)
axes = [(1,0,0),(0,1,0),(0,0,1)]
fixtures = [
    (2, [(0,1,axes[0])], 0, 0),
    (1, [(0,0,axes[0])], 1, 1),
    (1, [(0,0,t) for t in axes[:2]], 2, 2),
    (1, [(0,0,t) for t in axes], 3, 3),
    (3, [(i,i,t) for i,t in enumerate(axes)], 3, 1),
    (1, [(0,0,t) for t in ((1,1,0),(1,-1,0),(0,0,1))], 3, 3),
    (3, [(0,1,(1,0,0)),(1,2,(0,1,0)),(0,2,(1,1,0))], 0, 0),
]
counts = Counter()
indexes = []
for idx, (n, edges, global_rank, maximum) in enumerate(fixtures):
    g = analyze(n, edges)
    assert (g["rank_global"], g["rank_max_component"]) == (global_rank, maximum)
    counts["known_case"] += 1
    vectors = [v for c in g["components"] for v in c["cycle_vectors"]]
    if vectors:
        matrix = Matrix(vectors).T
        exact = smith_normal_form(matrix, domain=ZZ)
        diagonal = [abs(int(exact[i,i])) for i in range(min(exact.shape)) if exact[i,i]]
        assert len(diagonal) == global_rank
        indexes.append({"case": idx, "smith_diag_global_subgroup": diagonal})
assert next(x for x in indexes if x["case"] == 5)["smith_diag_global_subgroup"] == [1,1,2]

def signature(result):
    return (result["rank_global"], result["rank_max_component"],
            sorted((c["n_nodes"],c["n_edges"],c["cycle_count"],c["rank"]) for c in result["components"]))

for case in range(250):
    n = rng.randrange(1,9)
    edges = [(rng.randrange(n),rng.randrange(n),tuple(rng.randint(-1,1) for _ in range(3)))
             for _ in range(rng.randrange(0,42))]
    a = analyze(n, edges)
    unique = sorted({edge_key(*edge) for edge in edges})
    uf = VoltageGraph()
    for _ in range(n):
        uf.atom()
    for edge in unique:
        uf.edge(*edge)
    assert (uf.rank,uf.components) == (a["rank_global"],a["n_components"])
    counts["independent_weighted_UF"] += 1
    for component in a["components"]:
        vectors = component["cycle_vectors"]
        assert (Matrix(vectors).rank() if vectors else 0) == component["rank"]
        counts["exact_sympy_component"] += 1
    perm = rng.sample(range(n), k=n)
    gauge = [tuple(rng.randint(-2,2) for _ in range(3)) for _ in range(n)]
    converted = []
    for i,j,t in unique:
        a1,b1,c1 = t
        # Determinant −1. Also apply site-representative gauge and reverse edges.
        u = (a1+b1,c1,b1)
        shift = tuple(x + y - z for x,y,z in zip(u,gauge[i],gauge[j],strict=True))
        converted.extend(((perm[j],perm[i],neg(shift)),(perm[i],perm[j],shift)))
    rng.shuffle(converted)
    assert signature(analyze(n,converted)) == signature(a)
    counts["GL3_gauge_reorder_reverse_duplicate"] += 1
with (root/"periodic_rank/math_validation.json").open("x") as f:
    json.dump({"status":"PASS","counts":dict(counts),"smith_cases":indexes}, f, indent=2)
print(counts)
