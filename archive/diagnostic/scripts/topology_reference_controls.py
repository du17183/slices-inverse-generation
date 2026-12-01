"""Frozen small known-CIF controls for interpretation of graph-reextraction diagnostics."""
import argparse
import csv
import hashlib
import json
import warnings
from collections import defaultdict
from pathlib import Path

from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure
from slices.core import SLICES


def key(row):
    return tuple(round(float(row[k]),8) for k in ("formation_energy_per_atom","band_gap"))


def prepare(data, target):
    csv_rows = list(csv.DictReader((data / "val_data.csv").open()))
    refs = defaultdict(list)
    for i, item in enumerate(json.loads((data / "cifs_filtered.json").read_text())):
        refs[key(item)].append(i)
    rank = lambda row: hashlib.sha256(("SL-MGPT-REFERENCE-v1:" + row["SLICES"]).encode()).hexdigest()
    parser = SLICES(relax_model="none")
    chosen = []
    for row in sorted(csv_rows,key=rank):
        if len(refs[key(row)]) != 1 or not parser.check_SLICES(row["SLICES"],strategy=4):
            continue
        chosen.append({"candidate_id": f"REF-{len(chosen):02d}", "SLICES": row["SLICES"],
                       "decode_eligible": True, "reference_index": refs[key(row)][0]})
        if len(chosen) >= 12:
            break
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(chosen,stream,indent=2)


def compare(data,target,results,out):
    chosen = {r["candidate_id"]:r for r in json.loads(target.read_text())}
    refs = json.loads((data / "cifs_filtered.json").read_text())
    matcher = StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,
                               attempt_supercell=False,comparator=ElementComparator())
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("once")
        for line in results.read_text().splitlines():
            record = json.loads(line)
            row = {"candidate_id":record["candidate_id"],"decode_status":record["decode_status"],
                   "reference_index":chosen[record["candidate_id"]]["reference_index"],
                   "quotient_isomorphic":record.get("quotient_species_isomorphic"),
                   "direct_labelled_exact":record.get("direct_labelled_edges_exact")}
            rows.append(row)
            if record["decode_status"] != "FULL_STRUCTURE_RETURNED":
                continue
            try:
                reference = Structure.from_str(refs[row["reference_index"]]["cif"],fmt="cif")
                rebuilt = Structure.from_file(record["structures"][-1])
                row["crystal_match"] = bool(matcher.fit(reference,rebuilt))
            except Exception as exc:
                row["match_error"] = f"{type(exc).__name__}: {exc}"
    with out.open("x") as stream:
        json.dump(rows,stream,indent=2)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--results",type=Path)
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    if not a.results:
        prepare(a.data,a.manifest)
    else:
        compare(a.data,a.manifest,a.results,a.out)


if __name__=="__main__":
    main()
