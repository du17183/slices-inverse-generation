"""Separate archival observations from new CPU single-point guard measurements."""
import json
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from slices.relax_backends import get_calculator

from geometry_common import OUT, read_snapshots, write_csv


@lru_cache(maxsize=2)
def calculator(size):
    return get_calculator(size, "cpu")[0]


def geometry_guard(s):
    volume = s.volume / len(s)
    if not np.isfinite(s.frac_coords).all() or not np.isfinite(volume) or volume <= 0:
        raise ValueError("invalid geometry")
    _, _, _, d = s.get_neighbor_list(10.)
    nearest = float(np.min(d)) if len(d) else None
    severe = bool(volume < 2. or (nearest is not None and nearest < .5))
    return dict(volume_A3_per_atom=float(volume), min_periodic_distance_A=nearest, severe_geometry=severe)


def physical(s, large=True):
    out = geometry_guard(s)
    if out["severe_geometry"]:
        return {**out, "physical_status":"GEOMETRIC_GUARD_BEFORE_MLIP"}
    atoms = AseAtomsAdaptor.get_atoms(s)
    try:
        atoms.calc = calculator("S")
        energy = float(atoms.get_potential_energy()) / len(s)
        force = np.linalg.norm(atoms.get_forces(),axis=1)
        if not np.isfinite(energy) or not np.isfinite(force).all():
            raise ValueError("nonfinite OAM-S outputs")
        out.update(OAMS_energy_eV_atom=energy, OAMS_MaxF_eV_A=float(max(force)), physical_status="PASS")
    except Exception as exc:
        out.update(physical_status="FAIL_OAMS", physical_error=f"{type(exc).__name__}: {exc}",
                   physical_traceback=traceback.format_exc())
    if large:
        try:
            atoms.calc = calculator("L")
            value = float(atoms.get_potential_energy()) / len(s)
            if not np.isfinite(value):
                raise ValueError("nonfinite OAM-L energy")
            out.update(OAML_energy_eV_atom=value, OAML_status="PASS")
        except Exception as exc:
            out.update(OAML_status="FAIL", OAML_error=f"{type(exc).__name__}: {exc}")
    return out


def diagnose(task):
    identity, stage, s = task
    return dict(candidate_id=identity["candidate_id"], group=identity["group"], stage=stage, **physical(s))


def main():
    warnings.filterwarnings("ignore")
    tasks = [(identity,stage,s) for identity,_,stages in read_snapshots() for stage,s in stages.items() if stage != "S3"]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool, (OUT / "B_singlepoint_progress.jsonl").open("x",buffering=1) as file:
        for row in pool.map(diagnose,tasks):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            rows.append(row)
    # S3 is a separate identity. Only reuse S2 model readout when P1.6
    # directly compared atomic positions/cell and found equality.
    indexed = {(r["candidate_id"],r["stage"]):r for r in rows}
    for ident,record,_ in read_snapshots():
        cid = ident["candidate_id"]
        details = record["observations"]["details"]
        if not details["s2_s3_exact"] or not details["oamL_arrays_exact"]:
            raise RuntimeError(f"Frozen stage alias was not qualified: {cid}")
        rows.append({**indexed[cid,"S2"], "stage":"S3","S2_identical":True,
                     "archived_OAML_energy_eV_atom":details["energy_EV_per_atom"]})
    write_csv(OUT / "geometry_stage_singlepoints.csv",rows)
    print("CPU stage guards",len(rows),flush=True)


if __name__=="__main__":
    main()
