"""Common periodic geometry and exact state identity for the four pilot structures."""
import hashlib
import json
import os
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha(f)


def _sha(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1048576), b""):
        h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".part")
    with pending.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(pending, path)


def policy():
    p = ROOT / "audit/protocol.json"
    if (p.with_suffix(".sha256").read_text().split()[0]
            if p.with_suffix(".sha256").exists() else (ROOT / "audit/protocol.sha256").read_text().split()[0]) != sha(p):
        raise ValueError("Protocol hash mismatch")
    return load(p)


def as_atoms(source):
    if isinstance(source, Atoms):
        return source.copy()
    if isinstance(source, Structure):
        s = source
    else:
        p = Path(source)
        s = Structure.from_dict(load(p)) if p.suffix == ".json" else Structure.from_file(p)
    return AseAtomsAdaptor.get_atoms(s)


def state_sha(atoms):
    h = hashlib.sha256()
    for a, dtype in [(atoms.numbers, "<i8"), (atoms.positions, "<f8"),
                     (atoms.cell.array, "<f8"), (atoms.pbc, "?")]:
        h.update(np.asarray(a, dtype=dtype).tobytes(order="C"))
    return h.hexdigest()


def short_distances(atoms, include_species=False):
    # Every atom has a periodic self-image within the shortest reported basis length.
    lengths = atoms.cell.lengths()
    radius = float(np.min(lengths)+1e-6)
    if include_species:
        radius = max(radius, 5.)
    i, j, d = neighbor_list("ijd", atoms, radius, self_interaction=False)
    if len(d) == 0 or not np.all(np.isfinite(d)):
        raise ValueError("Could not certify nearest periodic image")
    result = {"min_periodic_distance_A":float(d.min())}
    if include_species:
        sym = atoms.get_chemical_symbols()
        pairs = {}
        for a,b,x in zip(i,j,d):
            key = "-".join(sorted((sym[a],sym[b])))
            pairs[key] = min(pairs.get(key,float("inf")), float(x))
        per_atom = []
        for a in range(len(atoms)):
            ns = i == a
            nearest = d[ns].min()
            others = j[ns & (d <= nearest * 1.10 + 1e-9)]
            per_atom.append({
                "site":a, "element":sym[a], "first_shell_cutoff_A":float(nearest * 1.10),
                "neighbor_count":len(others),
                "species_counts":{e:sum(sym[b] == e for b in others) for e in sorted({sym[b] for b in others})}
            })
        result.update(nearest_distance_by_pair_A=pairs, first_shell_10pct_neighbors=per_atom)
    return result


def basic_geometry(atoms):
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all() or not np.all(atoms.pbc):
        raise ValueError("Non-finite or nonperiodic structure")
    singular = np.linalg.svd(atoms.cell.array, compute_uv=False)
    if singular[-1] <= 1e-6:
        raise ValueError("Degenerate cell")
    return {"volume_A3":float(atoms.get_volume()), "cell_condition":float(singular[0]/singular[-1]),
            "lattice_a_b_c_A":atoms.cell.lengths().tolist(), "angles_deg":atoms.cell.angles().tolist()}


def describe(atoms, plan):
    g = basic_geometry(atoms)
    g.update(short_distances(atoms, include_species=True))
    s = AseAtomsAdaptor.get_structure(atoms)
    sg = SpacegroupAnalyzer(s, symprec=plan["symmetry"]["symprec_A"], angle_tolerance=plan["symmetry"]["angle_tolerance_deg"])
    g.update(spacegroup=sg.get_space_group_symbol(), spacegroup_number=sg.get_space_group_number(),
             formula=s.composition.reduced_formula, n=len(s), state_sha256=state_sha(atoms))
    return g


def compare(target, ref, plan):
    a, b = as_atoms(target), as_atoms(ref)
    if not np.array_equal(a.numbers,b.numbers):
        raise ValueError("Pairing requires same atom order and species")
    da, db = describe(a, plan), describe(b, plan)
    delta = a.get_scaled_positions(wrap=False) - b.get_scaled_positions(wrap=False)
    periodic, _ = find_mic(delta @ b.cell.array, b.cell, pbc=True)
    # Translation removal uses the fixed atom order in the common cell.
    # Optimize the global origin as a candidate for every atom, choosing the smallest residual deterministically.
    candidates = []
    for offset in np.vstack([periodic, np.mean(periodic, axis=0), np.zeros(3)]):
        local, _ = find_mic(periodic - offset, b.cell, pbc=True)
        _, distance = find_mic(local - np.mean(local,axis=0), b.cell, pbc=True)
        candidates.append(float(np.sqrt(np.mean(distance**2))))
    matcher = StructureMatcher(**plan["matcher"])
    sm = matcher.fit(AseAtomsAdaptor.get_structure(a), AseAtomsAdaptor.get_structure(b), symmetric=True)
    return {"relative_volume_pct": 100*(da["volume_A3"]/db["volume_A3"]-1),
            "delta_lattice_lengths_A":(np.array(da["lattice_a_b_c_A"])-db["lattice_a_b_c_A"]).tolist(),
            "delta_angles_deg":(np.array(da["angles_deg"])-db["angles_deg"]).tolist(),
            "fixed_identity_periodic_rmsd_A":min(candidates), "structurematcher_fit":bool(sm),
            "delta_min_periodic_distance_A":da["min_periodic_distance_A"]-db["min_periodic_distance_A"],
            "reference_spacegroup": db["spacegroup_number"], "target_spacegroup": da["spacegroup_number"],
            "reference_nearest_by_pair_A":db["nearest_distance_by_pair_A"],
            "target_nearest_by_pair_A":da["nearest_distance_by_pair_A"]}
