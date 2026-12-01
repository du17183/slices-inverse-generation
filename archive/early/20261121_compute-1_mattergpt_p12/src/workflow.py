import json
import sys
import warnings

import numpy as np
from pymatgen.core import Structure

from pilot import ROOT, grid_at, run_job, si_path, sssp_cutoffs, write_json


def agreement(a, b, n, include_fe=True):
    result = {
        "abs_dE_eV_atom": abs(a["total_energy_eV"] - b["total_energy_eV"]) / n if include_fe else None,
        "max_dF_eV_A": float(np.linalg.norm(np.array(a["force_eV_A"])-np.array(b["force_eV_A"]),
                                          axis=1).max()) if include_fe else None,
        "max_dStress_GPa": float(np.abs(np.array(a["stress_GPa"])-np.array(b["stress_GPa"])).max())
            if include_fe else None,
        "same_class": a.get("classification") == b.get("classification")
            and a.get("classification") in ("metal", "insulator_or_semiconductor"),
    }
    for key, col in [("indirect_gap_eV", "abs_dIndirect_gap_eV"), ("direct_gap_eV", "abs_dDirect_gap_eV")]:
        v, w = a.get(key), b.get(key)
        result[col] = abs(v-w) if v is not None and w is not None else None
    result["pass"] = (result["same_class"] and result["abs_dIndirect_gap_eV"] is not None
                      and result["abs_dIndirect_gap_eV"] <= .05
                      and ((result["abs_dDirect_gap_eV"] is not None and result["abs_dDirect_gap_eV"] <= .05)
                           or (a.get("classification") == "metal" and b.get("classification") == "metal"))
                      and (not include_fe or (result["abs_dE_eV_atom"] <= .010 and
                           result["max_dF_eV_A"] <= .02 and result["max_dStress_GPa"] <= .5)))
    return result


def dos_file(directory):
    with np.load(directory / "spectrum.npz", allow_pickle=False) as data:
        eigen = data["eigenvalues_eV"]
        weight = data["weights_qe"] / data["weights_qe"].sum()
    axis = np.linspace(np.min(eigen)-.2, np.max(eigen)+.2, 800)
    sigma = .05
    dos = np.zeros(len(axis))
    for row, w in zip(eigen, weight):
        dos += w * np.exp(-.5 * ((axis[:, None] - row[None, :]) / sigma)**2).sum(axis=1)
    dos /= sigma * np.sqrt(2 * np.pi)
    np.savetxt(directory / "gaussian_DOS.csv", np.column_stack((axis, dos)), delimiter=",",
               header="energy_eV,weighted_band_density_per_eV_sigma0p05", comments="")


def process(formula, cores):
    s = Structure.from_dict(json.loads((ROOT / "structures" / formula / "normalized.json").read_text()))
    result_path = ROOT / "structures" / formula / "workflow_status.json"
    outcome = {"formula": formula, "tasks": [], "comparison": [], "pass": False}

    def save():
        write_json(result_path, outcome)

    def job(name, mode, structure, spacing, cutoffs, spin="none", parent=None, points=None):
        grid = grid_at(structure, spacing) if points is None else None
        row, p = run_job(formula, name, structure, mode, grid, cutoffs, spin, cores, parent, points)
        outcome["tasks"].append(row["id"])
        save()
        if not row["pass_execution"]:
            raise RuntimeError(f"DFT job failed: {row['id']}")
        return row, p

    def contrast(family, a, b, include_fe=True):
        row = {"family": family, "a": a["id"], "b": b["id"], **agreement(a, b, len(s), include_fe)}
        outcome["comparison"].append(row)
        save()
        return row["pass"]

    try:
        outcome["stage"] = "spin_initialization" if formula == "AgS" else "initial_scf"
        spin = "none"
        low = sssp_cutoffs(s, 1.)
        high = sssp_cutoffs(s, 1.20)
        spin_rows = []
        for initial in (("none", "parallel", "staggered") if formula == "AgS" else ("none",)):
            try:
                row, _ = job(f"init_{initial}", "scf", s, .30, low, initial)
            except RuntimeError:
                if formula != "AgS":
                    raise
                continue
            spin_rows.append(row)
        if not spin_rows:
            raise RuntimeError("No spin initialization converged")
        emin = min(row["total_energy_eV"] for row in spin_rows)
        near = [row for row in spin_rows if row["total_energy_eV"] <= emin + .001*len(s)]
        baseline = next((row for row in near if row["spin"] == "staggered"),
                        min(near, key=lambda row: row["total_energy_eV"]))
        spin = baseline["spin"]
        outcome.update(chosen_spin=spin, spin_initializations=[{
            k: row.get(k) for k in ("id", "total_energy_eV", "magnetization_total", "magnetization_absolute",
                                    "classification", "indirect_gap_eV")} for row in spin_rows])
        outcome["stage"] = "cutoff_convergence"
        fine_low, _ = job("cutoff_base", "scf", s, .22, low, spin)
        fine_high, _ = job("cutoff_120", "scf", s, .22, high, spin)
        cutoff_pass = contrast("cutoff", fine_low, fine_high)
        if not cutoff_pass:
            high = sssp_cutoffs(s, 1.44)
            extra, _ = job("cutoff_144", "scf", s, .22, high, spin)
            cutoff_pass = contrast("cutoff", fine_high, extra)
            fine_high = extra
        outcome["cutoff_pass"] = cutoff_pass
        outcome["stage"] = "kpoint_convergence"
        spacing = .16
        k_dense, _ = job("kpoint_dense", "scf", s, spacing, high, spin)
        k_pass = contrast("kpoint", fine_high, k_dense)
        if not k_pass:
            spacing = .12
            deeper, _ = job("kpoint_extra", "scf", s, spacing, high, spin)
            k_pass = contrast("kpoint", k_dense, deeper)
            k_dense = deeper
        outcome.update(kpoint_pass=k_pass, cutoffs=high, spacing=spacing)
        outcome["stage"] = "relax"
        relax, rpath = job("cell_ions", "vc-relax", s, spacing, high, spin)
        rs = Structure.from_dict(json.loads((rpath / "endpoint.json").read_text()))
        geometry_pass = (relax["bfgs_converged"] and relax["max_force_eV_A"] <= .02
                         and relax["max_abs_stress_GPa"] <= .5 and relax["min_periodic_distance_A"] >= .60
                         and relax["volume_A3"] > 0)
        outcome.update(geometry_pass=geometry_pass, volume_A3_initial=s.volume)
        if not geometry_pass:
            raise RuntimeError("Relaxed endpoint failed one or more frozen force, stress, or geometry checks")
        outcome["stage"] = "final_scf"
        final, final_path = job("final", "scf", rs, spacing, high, spin)
        outcome["final_scf_pass"] = (final["max_force_eV_A"] <= .02 and final["max_abs_stress_GPa"] <= .5)
        outcome["stage"] = "nscf"
        # Both are strictly denser than the final SCF. Allow a denser pair when SCF needed a finer mesh.
        steps = (.16, .12) if spacing > .16 else ((.14, .12) if spacing > .12 else (.105, .09))
        if grid_at(rs, steps[0]) == grid_at(rs, spacing):
            steps = (min(steps[0], .11), min(steps[1], .085))
        nscf1, _ = job("uniform_1", "nscf", rs, steps[0], high, spin, final_path)
        nscf2, npath = job("uniform_2", "nscf", rs, steps[1], high, spin, final_path)
        dos_file(npath)
        outcome["gap_pass"] = contrast("nscf_gap", nscf1, nscf2, include_fe=False)
        outcome["primary_spectrum"] = nscf2["id"]
        if formula == "Si":
            outcome["stage"] = "si_bands_path"
            points, markers = si_path(rs)
            _, bpath = job("representative_path", "bands", rs, None, high, spin, final_path, points)
            write_json(bpath / "path_markers.json", {"indices_and_labels": markers, "points_crystal": points.tolist()})
        outcome["stage"] = "complete"
        outcome["pass"] = (cutoff_pass and k_pass and geometry_pass and outcome["final_scf_pass"]
                           and outcome["gap_pass"] and (formula != "AgS" or len(spin_rows) == 3))
    except Exception as exc:
        import traceback
        outcome["error"] = repr(exc)
        outcome["exception_traceback"] = traceback.format_exc()
        print(outcome["exception_traceback"], flush=True)
    save()


def main():
    benchmark = json.loads((ROOT / "audit/parallel_benchmark.json").read_text())
    cpus = [r[1] for r in json.loads((ROOT / "audit/cpu_selection.json").read_text())["selected"]]
    formulas = sys.argv[1:] or ["Si", "NaCl", "BaS", "AgS"]
    for formula in formulas:
        process(formula, cpus[:benchmark["chosen"]])


if __name__ == "__main__":
    main()
