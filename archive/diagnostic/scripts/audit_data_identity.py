"""Check label-based CIF correspondence and structural overlap without changing the split."""
import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure


def key(row):
    return tuple(round(float(row[k]), 8) for k in ("formation_energy_per_atom", "band_gap"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    by_label = defaultdict(list)
    with (args.data / "cifs_filtered.json").open() as source:
        for index, record in enumerate(json.load(source)):
            by_label[key(record)].append((index, record["cif"]))
    labels = defaultdict(list)
    for split in ("train", "val"):
        with (args.data / f"{split}_data.csv").open() as source:
            for index, row in enumerate(csv.DictReader(source)):
                labels[key(row)].append((split, index))
    groups = {split: defaultdict(list) for split in ("train", "val")}
    unknown, errors, matches = [], [], []
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("once")
        for sig, indices in labels.items():
            cifs = by_label[sig]
            if len(indices) != len(cifs) or not cifs or len({split for split, _ in indices}) != 1:
                unknown.append({"label": sig, "csv_rows": indices, "cif_rows": [i for i, _ in cifs]})
                continue
            split = indices[0][0]
            if len(indices) > 1:
                unknown.append({"label": sig, "reason": "individual row pairing ambiguous, split uniquely inferred",
                                "csv_rows": indices, "cif_rows": [i for i, _ in cifs]})
            for i, text in cifs:
                try:
                    st = Structure.from_str(text, fmt="cif")
                    groups[split][st.composition.element_composition.reduced_formula].append((i, st))
                except Exception as exc:
                    errors.append({"cif": i, "error": f"{type(exc).__name__}: {exc}"})
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True,
                               scale=True, attempt_supercell=False, comparator=ElementComparator())
    tried = 0
    for comp, validation in groups["val"].items():
        for vi, vs in validation:
            for ti, ts in groups["train"][comp]:
                tried += 1
                if matcher.fit(vs, ts):
                    matches.append({"train_cif_index": ti, "val_cif_index": vi, "reduced_formula": comp})
    result = {"label_pair_rule": "round formation energy and band gap to 8 decimals",
              "cifs_within_split_inferred_from_labels": {k: sum(map(len,v.values())) for k,v in groups.items()},
              "no_unique_csv_to_cif_identity": unknown, "parse_failures": errors,
              "cross_split_same_composition_pairs": tried, "cross_split_structural_matches": matches}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
    print({k: len(v) if isinstance(v,list) else v for k,v in result.items()})


if __name__ == "__main__":
    main()
