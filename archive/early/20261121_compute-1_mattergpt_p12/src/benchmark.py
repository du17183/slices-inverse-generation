import json
from pathlib import Path

from pymatgen.core import Structure

from pilot import ROOT, grid_at, run_job, select_cores, sssp_cutoffs, write_json

s = Structure.from_dict(json.loads((ROOT / "structures/Si/normalized.json").read_text()))
cores = select_cores()
results = []
for n in (1, 2, 4, 8):
    result, path = run_job("Si", f"bench{n}", s, "scf", grid_at(s, .30),
                           sssp_cutoffs(s, 1), "none", cores[:n], timeout=300)
    results.append(result)
    if not result["pass_execution"]:
        raise SystemExit(f"Benchmark STOP. See {path}")
lowest_wall = min(r["wall_s"] for r in results)
selected = min((r for r in results if r["wall_s"] <= 1.25*lowest_wall), key=lambda r: r["cpu_core_h"])
energy_spread = (max(r["total_energy_eV"] for r in results) -
                 min(r["total_energy_eV"] for r in results)) / len(s)
if energy_spread > .010:
    raise SystemExit("Benchmark STOP. Rank-count energies exceed the fixed-geometry tolerance")
write_json(ROOT / "audit/parallel_benchmark.json", {"results": results, "chosen": selected["mpi"],
                                                   "energy_spread_eV_atom": energy_spread})
