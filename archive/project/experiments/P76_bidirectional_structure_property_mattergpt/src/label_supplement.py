"""Audit optional historical property assets without pooling protocols."""
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import ROOT, OUT, P26, P65, number, read, save


def main():
    paths = ROOT.parent / "experiments"
    p13 = paths / "20261121_compute-1_mattersim_p13"
    p14 = paths / "20261121_compute-1_mattersim_p14"
    p26_c = read(P26 / "P26_dataset_C_manifest.csv")
    original = read(P26 / "P26_dataset_A_manifest.csv")
    seen = {}
    for r in original:
        for mat in r["Source_Material_IDs"].split(";"):
            seen.setdefault(mat.strip(),set()).add(r["Split"])
    joined = []
    for row in read(p13 / "bandgap/alignn_geometry_consistent.csv"):
        if row["geometry"] != "pbe_final" or row["status"] != "PASS":
            continue
        p, y = number(row["prediction_eV"]),number(row["pbe_indirect_eV"])
        if p is not None and y is not None:
            joined.append(dict(formula=row["formula"], estimate=p, reference=y, cif_state=row["source_sha256"]))
    gap_panel = read(p14 / "bandgap/alignn_predictions.csv")
    result = dict(local_cross_split_material_ids=sorted(k for k,v in seen.items() if k and len(v)>1),
        alex_archive_counts=Counter(f"{r['admission']}|{'finite' if number(r['band_gap_eV']) is not None else 'missing'}" for r in p26_c),
        alex_authorized_for_supervised_gate=0,
        P13_HTS_QE_gap_pairs=joined, P13_HTS_QE_gap_mae=float(np.mean([abs(r["estimate"]-r["reference"]) for r in joined])),
        P14_historical_gap_archive_rows=len(gap_panel),
        P14_mix_into_primary=False)
    save("data_audit/label_supplement.json", result)


if __name__ == "__main__":
    main()
