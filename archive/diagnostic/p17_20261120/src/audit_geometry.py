"""Audit frozen stages and run lattice-versus-site swap diagnostics."""
import json
import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from geometry_common import OUT, P16, TOLERANCES, as_json, detect, gram, hybrid, nearest_metric, read_snapshots, write_csv
from periodic_graph_validator import parse_text


def receipts():
    # P1.5 instrumented the native optimizer; only exact SLICES + matching S1
    # fractional coordinates and cell can identify its receipt for this endpoint.
    import csv
    old = P16.parents[2] / "p15_20261120/results/p15/rule_comparison_gpu"
    by_id = {}
    with (old / "unified_metrics.csv").open() as file:
        by_id.update((row["candidate_id"], row["SLICES"]) for row in csv.DictReader(file))
    control = old.parent / "checker_control_manifest.json"
    by_id.update((row["candidate_id"], row["SLICES"]) for row in json.loads(control.read_text()))
    result = {}
    for folder in (old, old.parent / "checker_control_decode"):
        for p in folder.rglob("decode_progress.jsonl"):
            for line in p.read_text().splitlines():
                row = json.loads(line)
                if row.get("structures") and row["candidate_id"] in by_id:
                    row["receipt_path"] = str(p)
                    result[row["candidate_id"]] = (by_id[row["candidate_id"]], row)
    return result


def periodic_rms(a, b):
    if tuple(a.species) != tuple(b.species):
        raise ValueError("invalid coordinate correspondence")
    sites = np.arange(len(a))
    values = [b.lattice.get_distance_and_image(a.frac_coords[i], b.frac_coords[i])[0] for i in sites]
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    metrics, flips, stage_rows, transitions = [], [], [], []
    exact = receipts()
    for row, record, stages in read_snapshots():
        target = row["target_system"]
        cid = row["candidate_id"]
        source_group = parse_text(row["text"]).space_group
        before = None
        prior_gram = None
        result = {}
        for stage in ("S0", "S1", "S1_preopt", "S2", "S3"):
            s = stages[stage]
            g = gram(s)
            lattice_info = detect(type(s)(s.lattice, ["He"], [[0., 0., 0.]]), .01)
            try:
                ds = SpacegroupAnalyzer(s, symprec=.20).get_symmetry_dataset()
                transform = ds.transformation_matrix
            except Exception:
                transform = None
            error, setting, *_ = nearest_metric(g, target, transform)
            metric = dict(candidate_id=cid, group=row["group"], stage=stage,
                          target_system=target, encoded_group=source_group,
                          lattice_matrix=as_json(s.lattice.matrix), gram_A2=as_json(g),
                          lengths_A=as_json(s.lattice.abc), angles_deg=as_json(s.lattice.angles),
                          site_elements=json.dumps([str(x) for x in s.species]),
                          fractional_coordinates=as_json(s.frac_coords), volume_A3=float(s.volume),
                          lattice_holohedry_at_001=lattice_info["system"], metric_setting=setting,
                          examined_metric_relative_residual=error)
            if before is not None:
                metric.update(delta_gram_A2=float(np.linalg.norm(g - prior_gram)), delta_sites_A=periodic_rms(before,s))
            details = record["observations"]["details"]
            measure = dict(energy_eV_per_atom=None, max_force_eV_A=None, steps=None, converged=None,
                           telemetry_note="Unavailable in archived stage snapshot")
            if stage == "S1_preopt":
                pre = details.get("preopt_record") or {}
                measure.update(preopt_applied=pre.get("applied"), preopt_pair_radius_ratio=pre.get("ratio"),
                               telemetry_note="Archived overlap preoptimization. Iterations and convergence absent.")
            if stage == "S0":
                measure["telemetry_note"] = "Initial scaled embedding; no optimizer steps applicable."
            if stage == "S3":
                measure.update(energy_eV_per_atom=details["energy_EV_per_atom"],
                               telemetry_note="OAM-L single-point energy. Archived snapshot lacks force/step/convergence.")
            matched = exact.get(cid)
            receipt = matched[1] if matched and matched[0] == row["text"] else None
            if receipt and receipt.get("structures"):
                receipt_pos = {"S0":0,"S1":1,"S2":2,"S3":2}.get(stage)
                cif_paths = receipt["structures"]
                if receipt_pos is not None and len(cif_paths) > receipt_pos:
                    from pymatgen.core import Structure
                    try:
                        old = Structure.from_file(cif_paths[receipt_pos])
                        array_match = (tuple(s.species) == tuple(old.species) and
                                       np.allclose(s.lattice.matrix, old.lattice.matrix, atol=2e-6, rtol=0) and
                                       periodic_rms(s, old) < 2e-6)
                    except (OSError, ValueError, TypeError, IndexError) as exc:
                        array_match = False
                        measure.update(legacy_CIF_read_error=f"{type(exc).__name__}: {exc}")
                    measure.update(legacy_CIF_path=cif_paths[receipt_pos], legacy_CIF_array_match=bool(array_match))
                    if array_match and stage=="S1":
                        measure.update(steps=receipt.get("fit_steps"), converged=receipt.get("fit_converged"),
                                       optimization_status=receipt.get("fit_task"), evidence_path=receipt["receipt_path"],
                                       telemetry_note="Verified P1.5 same-text, numerically matching archived stage receipt. GFN-FF objective not eV.")
                    if array_match and stage in ("S2","S3"):
                        measure.update(steps=receipt.get("relax_steps"), converged=receipt.get("relax_converged"),
                                       evidence_path=receipt["receipt_path"],
                                       telemetry_note="Verified P1.5 same-text, numerically matching archived stage receipt. No saved MaxF.")
            metrics.append(metric)
            stage_rows.append({**metric,**measure})
            for tol in TOLERANCES:
                result[(stage,tol)] = detect(s,tol)
            before, prior_gram = s, g
        for (stage,tol), data in result.items():
            transitions.append(dict(candidate_id=cid, group=row["group"], comparison=stage, tolerance_A=tol,
                                    target=target, geometry_system=data["system"], space_group=data["group"],
                                    status=data["status"], error=data.get("error"),
                                    hit=None if data["system"] is None else data["system"]==target))
        for tol in TOLERANCES:
            s0, s1 = (result[(key,tol)] for key in ("S0","S1"))
            hits = [None if data["system"] is None else data["system"]==target for data in (s0,s1)]
            a = detect(hybrid(stages["S1"],stages["S0"]),tol)
            b = detect(hybrid(stages["S0"],stages["S1"]),tol)
            lattice_hit = None if a["system"] is None else a["system"]==target
            sites_hit = None if b["system"] is None else b["system"]==target
            label = "not_loss"
            if hits == [True, False]:
                if lattice_hit is None or sites_hit is None:
                    label = "detector_failure"
                elif not lattice_hit and sites_hit:
                    label = "cell_change_sufficient"
                elif lattice_hit and not sites_hit:
                    label = "site_change_sufficient"
                elif not lattice_hit and not sites_hit:
                    label = "either_change_sufficient"
                else:
                    label = "combined_change_required"
            flips.append(dict(candidate_id=cid, group=row["group"], tolerance_A=tol, target=target, encoded_group=source_group,
                              before_hit=hits[0],after_hit=hits[1], lattice_only_system=a["system"], site_only_system=b["system"],
                              lattice_only_hit=lattice_hit, site_only_hit=sites_hit, counterfactual_attribution=label))
    write_csv(OUT / "lattice_metric_changes.csv", metrics)
    write_csv(OUT / "geometry_stage_observations.csv", stage_rows)
    write_csv(OUT / "symmetry_transition.csv", transitions)
    write_csv(OUT / "symmetry_swaps.csv", flips)
    print(len(stage_rows),len(transitions),len(flips),flush=True)


if __name__=="__main__":
    main()
