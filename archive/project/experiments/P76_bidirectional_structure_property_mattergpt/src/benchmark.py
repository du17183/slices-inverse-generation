"""Recompute P76-A comparisons from CIF-keyed frozen P65 prediction rows."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from pymatgen.core import Composition
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
P65 = ROOT / "experiments/P65_evaluation_reliability_audit/p0_validation"
P26 = ROOT / "experiments/P26_dataset_reconstruction/reports"
P12 = ROOT.parent / "experiments/20261121_compute-1_mattergpt_p12/results"
THRESHOLDS = (0.0, 0.01, 0.05, 0.10)
WINDOWS = (0.15, 0.25, 0.35, 0.50)
TARGET = -1.0


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_table(name, data):
    if not data:
        return
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def features(formula):
    vector = np.zeros(118)
    for element, fraction in Composition(formula).fractional_composition.items():
        vector[element.Z - 1] = fraction
    return vector


def formula_key(formula):
    return tuple(sorted(Composition(formula).reduced_composition.get_el_amt_dict().items()))


def correlation(fn, x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return number(fn(x, y).statistic)


def cluster_ci(blocks):
    values = list(blocks.values())
    if not values:
        return None
    rng = np.random.default_rng(76116)
    total = np.asarray([sum(v) for v in values])
    sizes = np.asarray([len(v) for v in values])
    indexes = rng.integers(len(values), size=(2000, len(values)))
    return np.quantile(total[indexes].sum(1) / sizes[indexes].sum(1), [.025, .975]).tolist()


def metrics(label, panel, key):
    ok = [r for r in panel if r[key] is not None]
    obs = np.array([r["target"] for r in ok])
    pred = np.array([r[key] for r in ok])
    delta = pred - obs
    improvement = defaultdict(list)
    for r in ok:
        improvement[r["formula"]].append(
            abs(r["Composition_Ridge"] - r["target"]) - abs(r[key] - r["target"])
        )
    results = dict(
        panel=label, method=key, requested=len(panel), finite=len(ok), coverage=len(ok) / len(panel),
        mae=np.mean(abs(delta)), rmse=np.mean(delta**2)**.5, bias=np.mean(delta),
        r2=1-np.sum(delta**2)/np.sum((obs-obs.mean())**2),
        spearman=correlation(spearmanr, obs, pred), pearson=correlation(pearsonr, obs, pred),
        ridge_mae_minus_method_ci=cluster_ci(improvement),
    )
    windows = []
    for half in WINDOWS:
        truth = abs(obs - TARGET) <= half
        hit = abs(pred - TARGET) <= half
        tp, fp, fn, tn = (int(x.sum()) for x in (hit & truth, hit & ~truth, ~hit & truth, ~hit & ~truth))
        missed = sum(r[key] is None and abs(r["target"] - TARGET) <= half for r in panel)
        boundary = abs(abs(pred - TARGET) - half) <= .10
        windows.append(dict(
            panel=label, method=key, target=TARGET, half=half, n=len(panel), tp=tp, fp=fp,
            fn=fn, tn=tn, failed=len(panel)-len(ok), positive_failed=missed,
            precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn+missed) if tp+fn+missed else None,
            false_positive_rate=fp/(fp+tn) if fp+tn else None, accuracy=(tp+tn)/len(panel),
            boundary_n=int(boundary.sum()), boundary_flip=int((boundary & (hit != truth)).sum()),
        ))
    return results, windows


def ranking(panel_name, panel, key):
    groups = defaultdict(list)
    for row in panel:
        if row[key] is not None:
            groups[formula_key(row["formula"])].append(row)
    for threshold in THRESHOLDS:
        rates, taus, rs = {}, [], []
        pairs = 0
        errors = []
        for f, members in groups.items():
            if len(members) < 2:
                continue
            chosen = []
            for a, b in combinations(members, 2):
                if a["cif_sha"] == b["cif_sha"]:
                    raise ValueError("Duplicate CIF in ranking panel")
                d = a["target"] - b["target"]
                if d == 0 or abs(d) < threshold:
                    continue
                p = a[key] - b[key]
                chosen.append(.5 if p == 0 else float(np.sign(p) == np.sign(d)))
                errors.append(abs(d-p))
            if chosen:
                rates[f] = [np.mean(chosen)]
                pairs += len(chosen)
                labels = [u["target"] for u in members]
                preds = [u[key] for u in members]
                taus.append(correlation(kendalltau, labels, preds))
                rs.append(correlation(spearmanr, labels, preds))
        avg = lambda a: number(np.mean([v for v in a if v is not None])) if any(v is not None for v in a) else None
        yield dict(panel=panel_name, method=key, min_abs_dy=threshold, groups=len(rates), pairs=pairs,
                   ranking_accuracy=avg([v[0] for v in rates.values()]), ranking_ci=cluster_ci(rates),
                   mean_group_kendall=avg(taus), mean_group_spearman=avg(rs), pair_difference_mae=avg(errors))


def dataset_audit():
    rows = read(P26 / "P26_dataset_A_manifest.csv")
    counts, split_ids, by_cif, by_text, formulas = {}, defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    assigned = []
    for split in ("train", "val", "test"):
        original = read(ROOT / "data/splits" / f"{split}.csv")
        counts[split] = dict(rows=len(original), eform=sum(number(r["formation_energy_per_atom"]) is not None for r in original),
                             gap=sum(number(r["band_gap"]) is not None for r in original),
                             zero_gap=sum(number(r["band_gap"]) == 0 for r in original))
    for r in rows:
        s = r["Split"]
        for d, k in ((split_ids, "Group_ID"), (by_cif, "CIF_SHA256"), (by_text, "SLICES"), (formulas, "Composition")):
            if r[k]:
                d[r[k]].add(s)
        assigned.append({k:r[k] for k in ("Structure_ID","Group_ID","Split","Source_Material_IDs","CIF_SHA256","Composition",
                                          "Formation_Energy_eV_per_atom","Band_Gap_eV","Calculation_Method","Eligible_Method_Strict")})
    write_table("data_audit/split_rows.csv", assigned)
    external = read(P26 / "P26_dataset_B_manifest.csv")
    secondary = read(P26 / "P26_dataset_C_manifest.csv")
    dft = read(P12 / "DFT_Results.csv")
    return dict(split=counts, manifest_rows=len(rows), manifest_split_counts=Counter(r["Split"] for r in rows),
                manifest_method_status=Counter(r["Eligible_Method_Strict"] for r in rows),
                intersplit_group=sum(len(s)>1 for s in split_ids.values()),
                intersplit_cif=sum(len(s)>1 for s in by_cif.values()),
                intersplit_text=sum(len(s)>1 for s in by_text.values()),
                intersplit_formula=sum(len(s)>1 for s in formulas.values()),
                external_P26_B=dict(rows=len(external), fields=list(external[0]), eform=sum(number(r.get("Formation_Energy_eV_per_atom")) is not None for r in external),
                                    gap=sum(number(r.get("Band_Gap_eV")) is not None for r in external)),
                P26_C=dict(rows=len(secondary), fields=list(secondary[0]), eform=sum(number(r.get("Formation_Energy_eV_per_atom")) is not None for r in secondary),
                           gap=sum(number(r.get("Band_Gap_eV")) is not None for r in secondary)),
                independent_QE_P12=dict(rows=len(dft), eform=sum(number(r["DFT_formation_energy_eV_atom"]) is not None for r in dft),
                                        gap=sum(number(r["indirect_gap_eV"]) is not None for r in dft)),
                holdout_status=Counter(r["status"] for r in read(P65 / "holdout_admission.csv")))


def main():
    train = [r for r in read(P65 / "local_training_and_calibration_manifest.csv") if r["source"] == "project_train"]
    if len({r["cif_sha"] for r in train}) != len(train):
        raise ValueError("Train CIFs have duplicates")
    x = np.stack([features(r["formula"]) for r in train])
    y = np.array([float(r["target"]) for r in train])
    observed = x.any(0)
    fit = Ridge(alpha=1).fit(x[:, observed], y)
    train_forms = {formula_key(r["formula"]) for r in train}
    train_cif = {r["cif_sha"] for r in train}
    outputs = []
    panels = defaultdict(list)
    for r in read(P65 / "proxy_and_baselines.csv"):
        f = features(r["formula"])
        row = dict(group=r["group"], panel=r["source"], method_status=r["method"], cif_sha=r["cif_sha"],
                   material=r["material"], formula=r["formula"], target=float(r["target"]), P0=number(r["value"]),
                   Composition_Ridge=float(fit.predict(f[None, observed])[0]), P65_B1=number(r["B1"]),
                   strict_composition_holdout=formula_key(r["formula"]) not in train_forms,
                   unseen_element=bool(f[~observed].any()),
                   exact_train_CIF=r["cif_sha"] in train_cif)
        if row["panel"] != "project_train_same_formula_diagnostic":
            if row["exact_train_CIF"]:
                raise ValueError("Direct training CIF overlap in accepted cohort")
            panels[row["panel"]].append(row)
            if row["strict_composition_holdout"]:
                panels[row["panel"]+"_composition_heldout"].append(row)
        outputs.append(row)
    write_table("evaluators/cif_keyed_predictions.csv", outputs)
    all_metrics, all_windows, all_ranks = [], [], []
    for name, group in sorted(panels.items()):
        for key in ("Composition_Ridge", "P65_B1", "P0"):
            ms, ws = metrics(name, group, key)
            all_metrics.append(ms)
            all_windows.extend(ws)
            all_ranks.extend(ranking(name, group, key))
    save("evaluators/benchmark.json", dict(fit_rows=len(train), rng=76116,
         train_support_q05_q95=np.quantile(y,[.05,.95]).tolist(), label_range=[min(y),max(y)],
         train_in_primary_window=int((abs(y-TARGET) <= .35).sum()), metrics=all_metrics, windows=all_windows,
         rankings=all_ranks, method_status=Counter(r["method_status"] for r in outputs)))
    write_table("evaluators/paired_metrics.csv", all_metrics)
    write_table("evaluators/window_metrics.csv", all_windows)
    write_table("evaluators/same_composition.csv", all_ranks)
    save("data_audit/summary.json", dataset_audit())


if __name__ == "__main__":
    main()
