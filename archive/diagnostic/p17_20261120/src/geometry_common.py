"""Common fixed-input geometry diagnostics and crystal metric parametrization."""
import csv
import json
from itertools import permutations, product
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
P16 = PARENT / "p16_20261120/results/p16"
OUT = ROOT / "results/p17"
TOLERANCES = (.01, .05, .10, .20)
SYSTEMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")
HEX = np.array([[1., -.5, 0.], [-.5, 1., 0.], [0., 0., 0.]])
F = np.array([[0., .5, .5], [.5, 0., .5], [.5, .5, 0.]])
I = np.array([[-.5, .5, .5], [.5, -.5, .5], [.5, .5, -.5]])
C = np.array([[.5, .5, 0.], [-.5, .5, 0.], [0., 0., 1.]])
A = C[np.ix_([2, 0, 1], [2, 0, 1])]


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def strict_json(path, data):
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False, indent=2)


def read_snapshots():
    for row in json.loads((P16 / "D_manifest.json").read_text()):
        p = P16 / "D_snapshots" / (row["candidate_id"] + ".json")
        record = json.loads(p.read_text())
        assert row == record["identity"]
        yield row, record, {k: Structure.from_dict(v) for k, v in record["structures"].items()}


def crystal_system(space_group):
    return next(s for s, end in zip(SYSTEMS, (2, 15, 74, 142, 167, 194, 230), strict=True) if space_group <= end)


def detect(structure, tolerance):
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=tolerance)
        ds = analyzer.get_symmetry_dataset()
        if ds is None:
            raise ValueError("spglib returned no dataset")
        return dict(system=analyzer.get_crystal_system(), group=int(ds.number), status="PASS")
    except Exception as exc:
        return dict(system=None, group=None, status="FAIL", error=f"{type(exc).__name__}: {exc}")


def gram(structure):
    rows = np.asarray(structure.lattice.matrix)
    return rows @ rows.T


def hybrid(cell_owner, position_owner):
    if tuple(cell_owner.species) != tuple(position_owner.species):
        raise ValueError("stage site order differs")
    return Structure(cell_owner.lattice, position_owner.species, position_owner.frac_coords)


def metric_bases(system):
    d = np.eye(3)
    diag = [np.outer(a, a) for a in d]
    off = [np.outer(d[a], d[b]) + np.outer(d[b], d[a]) for a, b in ((0, 1), (0, 2), (1, 2))]
    if system == "cubic":
        yield "cubic", [np.eye(3)], (np.eye(3), F, I)
    if system == "tetragonal":
        yield "tetragonal", [diag[0] + diag[1], diag[2]], (np.eye(3), I)
    if system == "orthorhombic":
        yield "orthorhombic", diag, (np.eye(3), C, A, I, F)
    if system == "monoclinic":
        yield "monoclinic_b", [*diag, off[1]], (np.eye(3), C, A)
    if system == "hexagonal":
        yield "hexagonal_120", [HEX, diag[2]], (np.eye(3),)
    if system == "trigonal":
        yield "trigonal_hexagonal_120", [HEX, diag[2]], (np.eye(3),)
        yield "trigonal_rhombohedral", [np.eye(3), np.ones((3, 3)) - np.eye(3)], (np.eye(3),)
    if system == "triclinic":
        yield "triclinic", [*diag, *off], (np.eye(3),)


# The small search is frozen. It covers signed axis relabeling and common primitive
# centered settings. The spglib transform, when available, adds a non-axis setting.
SIGNED = [np.diag(signs) @ np.eye(3)[list(order)] for order in permutations(range(3))
          for signs in product((-1, 1), repeat=3)]


def nearest_metric(g, system, transformation=None):
    result = None
    for name, basis, mappings in metric_bases(system):
        options = [p @ m for p in SIGNED for m in mappings]
        if transformation is not None:
            options += [np.asarray(transformation).T @ p for p in SIGNED]
        for p in options:
            frames = np.array([p @ b @ p.T for b in basis])
            columns = frames.reshape(len(frames), -1).T
            weights = np.linalg.lstsq(columns, g.ravel(), rcond=None)[0]
            projected = np.einsum("k,kij->ij", weights, frames)
            if np.linalg.eigvalsh(projected).min() <= 1e-6:
                continue
            error = float(np.linalg.norm(g - projected) / np.linalg.norm(g))
            if result is None or error < result[0] - 1e-12:
                result = (error, name, projected, frames, weights, p)
    if result is None:
        raise ValueError("no positive-definite metric in the examined settings")
    return result


def revised(g, species, coords):
    return Structure(Lattice(np.linalg.cholesky(g)), species, coords)


def as_json(array):
    return json.dumps(np.asarray(array).tolist(), allow_nan=False, separators=(",", ":"))
