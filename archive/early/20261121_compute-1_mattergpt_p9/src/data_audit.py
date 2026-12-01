"""Assemble the previously locked folds and deterministic CPU descriptors."""
import csv
import hashlib
import itertools
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from scipy.stats import pearsonr, spearmanr

from pathlib import Path
OUT = Path(__file__).resolve().parents[1]
DATA = json.loads((OUT / "audit/input_paths.json").read_text())
BASE = Path(DATA["dataset_root"])
P4 = Path(DATA["p4"])
FIELDS = ("formation_energy_per_atom", "band_gap")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    (OUT / path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def property_change(values):
    return {
        "n": len(values), "missing": int((~np.isfinite(values)).sum()),
        "min": float(np.min(values)), "max": float(np.max(values)),
        "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
        "quantiles_01_25_50_75_99": np.quantile(values, [.01,.25,.5,.75,.99]).tolist(),
        "zero": int((values == 0).sum()), "negative": int((values < 0).sum()),
        "positive": int((values > 0).sum()),
    }


def periodic_structure_features(structure, row):
    lattice = structure.lattice
    lengths = np.sort(lattice.abc)
    neighbors = structure.get_neighbor_list(5.0)
    distances = neighbors[3]
    coordination = np.bincount(neighbors[0][distances <= 3.2], minlength=len(structure))
    cutoff_hist = np.histogram(distances, bins=[0,1.5,2,2.5,3,3.5,4,4.5,5.01])[0] / len(structure)
    graph = row["official"]
    return np.r_[lattice.volume / len(structure), structure.density,
                 lengths / np.cbrt(lattice.volume), np.sort(lattice.angles),
                 np.mean(coordination), np.std(coordination), np.min(distances),
                 np.quantile(distances, [.1,.25,.5,.75]), cutoff_hist,
                 np.sum(distances < 1.0), graph["edge_count"] / len(structure),
                 graph["n_components"], graph["rank_global"], graph["rank_max_component"],
                 row["tokens"] / len(structure), row["symmetry"]["space_group"]]


def composition_features(row):
    symbols = row["elements"]
    weights = np.array(list(symbols.values()), dtype=float)
    weights /= weights.sum()
    elements = [Element(x) for x in symbols]
    fraction = np.zeros(118)
    fraction[[e.Z - 1 for e in elements]] = weights
    summary = []
    for attr in ("Z", "atomic_mass", "row", "group", "X", "atomic_radius", "mendeleev_no"):
        values = np.array([float(getattr(e, attr)) if getattr(e, attr) is not None else np.nan for e in elements])
        valid = np.isfinite(values)
        if not np.any(valid):
            summary.extend([0.] * 4 + [1.])
            continue
        w = weights[valid] / weights[valid].sum()
        v = values[valid]
        mean = np.sum(w * v)
        summary.extend([mean, np.sqrt(np.sum(w * (v-mean)**2)), min(v), max(v), 1.0 - weights[valid].sum()])
    return fraction, np.r_[fraction, summary, row["n_atoms_CIF"], len(symbols), -np.sum(weights*np.log(weights))]


def group_pairs(rows, field):
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row[field], []).append(i)
    return [pair for group in groups.values() for pair in itertools.combinations(group, 2)]


def main():
    contract = json.loads((P4 / "audit/dataset_manifest.json").read_text())
    for name, expected in contract["inputs"].items():
        assert digest(Path(name).read_bytes()) == expected, name
    raw_path = BASE / "upstream/MatterGPT/0_dataset/cifs_filtered.json"
    spec = json.loads((BASE / "p15_20261120/configs/split_manifest_v2.json").read_text())
    raw = json.loads(raw_path.read_text())
    rows = [json.loads(s) for s in (P4 / "periodic_rank/structures.jsonl").read_text().splitlines()]
    csv_by_hash = {}
    for fold, count in contract["folds"].items():
        with (BASE / f"p15_20261120/configs/{fold}.csv").open(newline="") as fp:
            records = list(csv.DictReader(fp))
            assert len(records) == count
            for row in records:
                key = (fold, digest(row["SLICES"].strip().encode()))
                assert key not in csv_by_hash
                csv_by_hash[key] = row
    mapping = {x["representative"]: x for x in spec["groups"]}
    assert len(rows) == len(mapping) == len(csv_by_hash) == 2379
    structures, comp, geom, frac = [], [], [], []
    with warnings.catch_warnings(record=True) as parse_warnings:
        warnings.simplefilter("once")
        for row in rows:
            identifier, split = row["id"], row["split"]
            item = raw[identifier]
            assert mapping[identifier]["split"] == split
            assert digest(item["cif"].encode()) == row["cif_sha256"]
            declared = csv_by_hash.pop((split, row["slices_sha256"]))
            for field in FIELDS:
                assert abs(float(declared[field]) - float(item[field])) < 1e-7, (identifier, field)
                assert float(item[field]) == row[field], (identifier, field)
            structure = Structure.from_str(item["cif"], fmt="cif")
            assert structure.composition.reduced_formula == row["reduced_formula"], identifier
            assert len(structure) == row["n_atoms_CIF"]
            structures.append(structure)
            f, c = composition_features(row)
            frac.append(f)
            comp.append(c)
            geom.append(periodic_structure_features(structure, row))
    assert not csv_by_hash
    splits = np.array([row["split"] for row in rows])
    y = np.array([[row[field] for field in FIELDS] for row in rows])
    assert np.all(np.isfinite(y))
    sc = {"raw_n": len(raw), "folds": dict(Counter(splits.tolist())),
          "raw_columns": sorted({field for item in raw for field in item}),
          "raw_aliases_removed": spec["matching_structure_pairs"],
          "warnings": sorted({str(w.message) for w in parse_warnings}),
          "checked_inputs": contract["inputs"], "fold_stats": {}}
    for fold in ("all","train","val","test"):
        values = y if fold == "all" else y[splits == fold]
        sc["fold_stats"][fold] = {field: property_change(values[:, i]) for i, field in enumerate(FIELDS)}
        sc["fold_stats"][fold]["pearson"] = float(pearsonr(*values.T).statistic)
        sc["fold_stats"][fold]["spearman"] = float(spearmanr(*values.T).statistic)
    normal = StructureMatcher(ltol=.2, stol=.3, angle_tol=5, primitive_cell=True, scale=True)
    loose = StructureMatcher(ltol=.25, stol=.4, angle_tol=8, primitive_cell=True, scale=True, attempt_supercell=True)
    leak = {}
    for field in ("cif_sha256", "slices_sha256", "reduced_formula", "prototype_proxy", "chem_system"):
        pairs = group_pairs(rows, field)
        dist = Counter("/".join(sorted((str(splits[a]), str(splits[b])))) for a,b in pairs)
        leak[field] = {"total_pairs": len(pairs), "pair_counts": dict(dist),
                       "test_rows_with_train": sum(row[field] in {r[field] for r in rows if r["split"]=="train"} for row in rows if row["split"]=="test")}
    pair_out = []
    for a,b in group_pairs(rows, "reduced_formula"):
        rr = {"id_a":rows[a]["id"], "id_b":rows[b]["id"], "split_a":rows[a]["split"],
              "split_b":rows[b]["split"], "formula":rows[a]["reduced_formula"],
              "match": bool(normal.fit(structures[a],structures[b])),
              "match_loose": bool(loose.fit(structures[a], structures[b]))}
        pair_out.append(rr)
    reverse_sample = [structures[i] for i in np.linspace(0,len(rows)-1,12,dtype=int)]
    leak["order_invariance_12"] = sum(bool(normal.fit(s, Structure.from_sites(list(s)[::-1]))) for s in reverse_sample)
    leak["matches_standard"] = [p for p in pair_out if p["match"]]
    leak["matches_loose"] = [p for p in pair_out if p["match_loose"]]
    with (OUT/"audit/structure_match_pairs.csv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(pair_out[0]))
        writer.writeheader()
        writer.writerows(pair_out)
    write_json("audit/dataset_measurements.json",sc)
    write_json("audit/leakage_measurements.json",leak)
    keys = ("id","split","cif_sha256","slices_sha256","reduced_formula","chem_system","n_atoms_CIF","prototype_proxy","prototype_complete","crystal_system")
    meta = [{**{k:r[k] for k in keys},"rank":r["official"]["rank_global"],"n_components":r["official"]["n_components"],"elements":list(r["elements"])} for r in rows]
    write_json("audit/row_identity.json",meta)
    np.savez_compressed(OUT/"audit/features.npz", composition=comp, geometry=geom, fractions=frac, y=y)
    print("Rows:",len(rows),"Feature dimensions:",len(comp[0]),len(geom[0]),"same-formula pairs:",len(pair_out))
    print({k:v for k,v in leak.items() if k not in {"chem_system","prototype_proxy"}})


if __name__ == "__main__":
    main()
