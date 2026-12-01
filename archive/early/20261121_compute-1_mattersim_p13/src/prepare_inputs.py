import csv
from pathlib import Path

import numpy as np

from structure_metrics import ROOT, as_atoms, compare, describe, load, policy, sha, state_sha, write_json

P12 = ROOT.parent / "20261121_compute-1_mattergpt_p12"
P11 = ROOT.parent / "20261121_compute-1_mattergpt_p11"
BANK = ROOT.parents[1] / "slices_baseline_diagnostic_20261120"


def stage(path, dest):
    raw = path.read_bytes()
    with dest.open("xb") as f:
        f.write(raw)
    return {"path": str(path), "sha256":sha(path), "copied_to":str(dest.relative_to(ROOT))}


def main():
    plan = policy()
    master_path = P11 / "audit/Candidate_Master_Table.csv"
    historical = P11 / "audit/Historical_Calculation_Records.csv"
    with master_path.open() as f:
        record_by_id = {r["request_id"]:r for r in csv.DictReader(f)}
    with historical.open() as f:
        receipt_rows = list(csv.DictReader(f))
    index = {}
    source_identity = []
    for f in plan["structures"]:
        old = "AgS" if f == "Ag2S2" else f
        directory = ROOT / "structures" / f
        folder = P12 / "structures" / old
        ident = load(folder / "identity.json")
        state = load(folder / "workflow_status.json")
        if sha(folder / "input.cif") != ident["CIF_ID"] or sha(ident["cif"]) != ident["CIF_ID"]:
            raise ValueError(f"Original bytes do not agree: {f}")
        copied = [stage(folder / n, directory / n) for n in ("input.cif","normalized.json","identity.json","workflow_status.json")]
        original = as_atoms(directory / "normalized.json")
        r = dict(formula=f, origin_raw_cif=ident["cif"], source_id=ident["request_id"] or ident["reference_entry_id"],
                 input_cif_sha256=ident["CIF_ID"], raw_descriptor=describe(original,plan),
                 dft_final_exists=f!="Ag2S2", dft_workflow_pass=state["pass"])
        phases = {}
        for name in ("kpoint_extra","kpoint_dense","cutoff_base","init_none"):
            path = P12 / "calculations/SCF" / f"{old}_{name}"
            if (path / "status.json").exists() and load(path / "status.json")["pass_execution"]:
                phases["input"] = path
                break
        if r["dft_final_exists"]:
            if not state["pass"]:
                raise ValueError(f"Reference not accepted by P12: {f}")
            phases["pbe_final"] = P12 / "calculations/SCF" / f"{old}_final"
            for n, dest in [("endpoint.cif","pbe_final.cif"),("endpoint.json","pbe_relax_endpoint.json")]:
                copied.append(stage(P12 / "calculations/Relax" / f"{old}_cell_ions" / n,directory / dest))
            copied.append(stage(phases["pbe_final"] / "input.json",directory / "pbe_final.json"))
            spectrum = P12 / "calculations/NSCF" / state["primary_spectrum"] / "status.json"
            sp = load(spectrum)
            r["pbe_indirect_gap_eV"] = sp["indirect_gap_eV"]
            r["pbe_direct_gap_eV"] = sp["direct_gap_eV"]
            r["pbe_spectrum_source"] = str(spectrum)
            copied.append(stage(spectrum,directory / "pbe_spectrum_status.json"))
        for name,path in phases.items():
            p = path / "status.json"
            values = load(p)
            actual = as_atoms(path / "input.json")
            a = original if name=="input" else as_atoms(directory / "pbe_final.json")
            if np.max(np.abs(actual.positions-a.positions))>1e-10 or np.max(np.abs(actual.cell.array-a.cell.array))>1e-10:
                raise ValueError(f"PBE pair geometry mismatch: {f} {name}")
            if not np.array_equal(actual.numbers,a.numbers):
                raise ValueError(f"Atomic order mismatch {f} {name}")
            # QE stdout/XML pressure-positive stress flips sign to ASE tension-positive.
            efs=dict(geometry=name, state_sha256=state_sha(a), energy_eV=values["total_energy_eV"],
                     energy_per_atom_eV=values["total_energy_eV"]/len(a),
                     forces_eV_A=values["force_eV_A"],
                     stress_GPa=(-np.asarray(values["stress_GPa"])).tolist(),
                     source=str(p), source_sha256=sha(p),
                     grid=values["grid"], cutoff_wfc_Ry=values["cutoff_wfc_Ry"],
                     admitted=name=="pbe_final" or f!="Ag2S2", stress_sign="ASE tensile positive")
            write_json(directory / f"pbe_{name}_efs.json", efs)
            for n in ("input.in","status.json","stdout.log"):
                copied.append(stage(path / n,directory / f"pbe_{name}_{n}"))
        if ident.get("request_id"):
            m = record_by_id[ident["request_id"]]
            if m["final_cif_sha256"] != ident["CIF_ID"]:
                raise ValueError("Historical proxy parent differs")
            r["historical"] = {key:m.get(key) for key in (
                "request_id","final_cif","final_cif_sha256","terminal_formation_energy_ml_eV_atom",
                "terminal_bandgap_alignn_eV","decode_receipt_source","stage_paths_json","decoder_backend",
                "matched_historical_reference","reconstruction_status","legacy_matched_reference_id")}
            r["historical"]["calculation_records"] = [
                x for x in receipt_rows if x.get("request_id") == ident["request_id"] and
                 x.get("record_kind","").lower().startswith("historical")]
            write_json(directory / "historical.json",r["historical"])
        index[f] = r
        source_identity.extend(copied)
    for n,p in [("P11 master",master_path),("P11 calculation receipts",historical),
                ("P11 manifest",P11/"FILES_SHA256SUMS"), ("P12 manifest",P12/"FILES_SHA256SUMS")]:
        source_identity.append(dict(label=n,path=str(p),sha256=sha(p)))
    for i in (6,7,8):
        p=ROOT.parent / f"20261121_compute-1_sli2cry_p{i}" / "README.md"
        source_identity.append(dict(label=f"P{i} source coverage",path=str(p),sha256=sha(p)))
    write_json(ROOT / "audit/source_manifest.json",{"inputs":index,"sources":source_identity})
    items = []
    for f,r in index.items():
        items.append({"formula":f,"source_id":r["source_id"],"source_path":r["origin_raw_cif"],
                      "sha256":r["input_cif_sha256"],"nat":r["raw_descriptor"]["n"],
                      "spacegroup":r["raw_descriptor"]["spacegroup_number"],
                      "lattice_a_b_c_A":r["raw_descriptor"]["lattice_a_b_c_A"],
                      "volume_A3":r["raw_descriptor"]["volume_A3"],"pbe_final_exists":r["dft_final_exists"]})
    with (ROOT / "audit/structure_manifest.csv").open("x") as f:
        w=csv.DictWriter(f, list(items[0]))
        w.writeheader()
        w.writerows(items)


if __name__ == "__main__":
    main()
