"""Same-CIF comparisons and exact-MP-ID exposure audit for P76-A."""
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import pearsonr, spearmanr

from benchmark import OUT, P65, metrics, ranking, correlation, number, read, save, write_table

ASSETS = {"ALIGNN_eform":"mp_e_form_alignnn", "ALIGNN_gap":"mp_gappbe_alignnn"}


def provenance():
    rows = [dict(r) for r in read(OUT / "evaluators/cif_keyed_predictions.csv")
            if r["panel"] != "project_train_same_formula_diagnostic"]
    details = defaultdict(list)
    for name, folder in ASSETS.items():
        zip_path = OUT / "evaluators" / f"{folder}_candidate.zip"
        with ZipFile(zip_path) as archive:
            id_sets = {k:set(v) for k,v in json.loads(archive.read(f"{folder}/ids_train_val_test.json")).items()}
            original = {}
            # Only the release's test export carries material IDs. The train
            # export is positional and has no authenticated row-level ID key.
            orig = io.StringIO(archive.read(f"{folder}/prediction_results_test_set.csv").decode())
            for r in csv.DictReader(orig):
                original[r["id"]] = number(r["target"])
        for row in rows:
            tag = next((k for k in ("id_train","id_val","id_test") if row["material"] in id_sets[k]), "absent_exact_id")
            value = original.get(row["material"])
            details[name].append(dict(panel=row["panel"], group=row["group"], material=row["material"],
                  exposure=tag, published_test_label=value,
                  p76_formation_label=number(row["target"]) if name == "ALIGNN_eform" else None))
    output = {}
    for name, rows in details.items():
        output[name] = {}
        for panel in sorted({r["panel"] for r in rows}):
            subset = [r for r in rows if r["panel"] == panel]
            published = [abs(r["published_test_label"]-r["p76_formation_label"])
                         for r in subset if r["published_test_label"] is not None and
                         r["p76_formation_label"] is not None]
            status = dict(Counter(r["exposure"] for r in subset))
            output[name][panel] = dict(n=len(subset), exposure=status, labels_joined=len(published),
                difference_median=float(np.median(published)) if published else None,
                exact_to_1e_6=sum(d<=1e-6 for d in published), exceeding_0_10=sum(d>.10 for d in published))
        write_table(f"evaluators/{name}_exposure.csv", rows)
    save("evaluators/alignn_exposure_summary.json", output)


def performance():
    path = OUT / "evaluators/alignn_rows.jsonl"
    timing = OUT / "evaluators/alignn_timing.json"
    if not timing.exists():
        raise RuntimeError("Complete ALIGNN inference receipt required")
    all_rows = [json.loads(line) for line in path.open()]
    if len(all_rows) != json.loads(timing.read_text())["rows"]:
        raise ValueError("Incomplete inference tape")
    panels = defaultdict(list)
    for r in all_rows:
        for field in ("target","Composition_Ridge","P0","P65_B1"):
            r[field] = number(r[field])
        panels[r["panel"]].append(r)
        if r["ALIGNN_eform_exposure"] == "absent_exact_id":
            panels[r["panel"]+"_alignn_exact_id_absent"].append(r)
            if r["strict_composition_holdout"] == "True":
                panels[r["panel"]+"_alignn_exact_id_absent_composition_heldout"].append(r)
    results, windows, ranks, gap, subgroups = [], [], [], [], []
    meta = {r["group"]: r for r in read(P65 / "proxy_and_baselines.csv")}
    for label, panel in sorted(panels.items()):
        for method in ("Composition_Ridge","P65_B1","P0","ALIGNN_eform"):
            vals, curves = metrics(label, panel, method)
            results.append(vals)
            windows.extend(curves)
            ranks.extend(ranking(label, panel, method))
        layers = defaultdict(list)
        for row in panel:
            d = meta[row["group"]]
            for key, value in (("crystal_system",d["system"] or "unknown"), ("size",d["size_bin"]),
                               ("energy",d["energy_bin"]),("training_chemistry_present",d["chemical_seen"]),
                               ("rare_elements",d["rare"])):
                layers[key,value].append(row)
        for (dimension, level), subset in sorted(layers.items()):
            for method in ("Composition_Ridge","P65_B1","P0","ALIGNN_eform"):
                diffs = [r[method]-r["target"] for r in subset if r[method] is not None]
                subgroups.append(dict(panel=label,dimension=dimension,level=level,method=method,
                       n=len(subset), n_finite=len(diffs),mae=number(np.mean(np.abs(diffs))) if diffs else None,
                       bias=number(np.mean(diffs)) if diffs else None))
        included = [r for r in panel if r["gap_target"] is not None and r["ALIGNN_gap"] is not None]
        y = np.asarray([r["gap_target"] for r in included])
        z = np.asarray([r["ALIGNN_gap"] for r in included])
        gap.append(dict(panel=label, n_requested=len(panel), n_finite=len(included), zero_label=int((y==0).sum()),
            mae=float(abs(z-y).mean()) if included else None, rmse=float(np.mean((z-y)**2)**.5) if included else None,
            bias=float((z-y).mean()) if included else None, spearman=correlation(spearmanr,y,z), pearson=correlation(pearsonr,y,z)))
    for key, records in (("same_CIF_metrics",results),("same_CIF_windows",windows),("same_CIF_rank",ranks),("gap_diagnostics",gap),("subgroups",subgroups)):
        write_table(f"evaluators/alignn_{key}.csv", records)


if __name__ == "__main__":
    provenance()
    if (OUT / "evaluators/alignn_timing.json").exists():
        performance()
