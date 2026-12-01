"""Audit the frozen panel and budget inputs without launching any DFT."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from assets import ROOT, P11, PSEUDO_SET, digest, write_json
from pilot import PANELS, grid_at


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(path, data):
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)


def structure_work(s, catalog):
    els = [e.symbol for e in s.composition.elements]
    ecut = max(catalog[e]["cutoff_wfc"] for e in els)
    grid = grid_at(s, .16)
    nk = math.prod(grid)
    return {"nat": len(s), "volume_A3": s.volume, "ecutwfc_reference_Ry": ecut, "grid_nk_no_symmetry": nk,
            "proxy_work": len(s)*s.volume*ecut**1.5*nk}


def main():
    master = {r["request_id"]: r for r in read(P11 / "audit/Candidate_Master_Table.csv")}
    design = read(P11 / "sampling/Stratified_Candidates.csv")
    frame = [r for r in design if r["design"] == "A_RANDOM" and r["n"] == "20"]
    assert len(frame) == 354 and len({r["structure_id"] for r in frame}) == 354
    selected = {r["request_id"]: r for r in read(P11 / "dft_protocol/DFT_Input_Manifest.csv")
                if r["scope"] == "A_RANDOM:20"}
    assert len(selected) == 20 == sum(r["selected"] == "True" for r in frame)
    assert all(r["authorization"] == "NOT_AUTHORIZED" for r in selected.values())
    catalog = json.loads((ROOT / "runtime/downloads" / f"{PSEUDO_SET}.json").read_text())
    rows = []
    for r in frame:
        record = master[r["request_id"]]
        p = Path(record["final_cif"])
        out = {key: r[key] for key in ("request_id", "structure_id", "CIF_ID", "stratum", "selected", "pi",
                                       "proxy_distance", "proxy_disagreement", "novelty")}
        try:
            if digest(p.read_bytes()) != r["CIF_ID"]:
                raise RuntimeError("CIF SHA mismatch")
            s = Structure.from_file(p)
            out.update(structure_work(s, catalog), sha_match=True,
                       formula=s.composition.reduced_formula,
                       elements=";".join(sorted(e.symbol for e in s.composition.elements)))
        except Exception as exc:
            out.update(error=repr(exc))
        rows.append(out)
    verified = [r for r in rows if r.get("sha_match")]
    assert {r["request_id"] for r in frame if r["selected"] == "True"} == set(selected)
    pilots = [json.loads((ROOT / "structures" / f / "identity.json").read_text()) for f in PANELS]
    for p in pilots:
        f = p["formula"]
        s = Structure.from_dict(json.loads((ROOT / "structures" / f / "normalized.json").read_text()))
        p.update(structure_work(s, catalog))
        if p["request_id"]:
            old = master[p["request_id"]]
            if old["final_cif_sha256"] != p["CIF_ID"]:
                raise ValueError(f"{f} historical score is attached to a different CIF")
            for key in ("terminal_formation_energy_ml_eV_atom", "terminal_bandgap_alignn_eV",
                        "matched_historical_reference", "legacy_matched_reference_id",
                        "composition_match", "reconstruction_status", "decoder_backend"):
                p[key] = old.get(key)
    table(ROOT / "audit/pilot_input_metadata.csv", pilots)
    table(ROOT / "audit/P11_cost_frame.csv", rows)
    write_json(ROOT / "audit/P11_cost_coverage.json", {
        "verified": len(verified), "panel": len(frame),
        "selected_verified": sum(r["selected"] == "True" for r in verified),
        "A20_source": str(P11 / "dft_protocol/DFT_Input_Manifest.csv"),
        "A20_source_sha256": digest((P11 / "dft_protocol/DFT_Input_Manifest.csv").read_bytes()),
    })


if __name__ == "__main__":
    main()
