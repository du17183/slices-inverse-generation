"""Reaggregate archived outputs without importing or calling any model."""
import csv
import hashlib
import json
import math
import platform
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
EXP = OUT.parent
ROOT = EXP.parent
P = {i: next(EXP.glob(f"P{i}_*")) for i in (79, 92, 93, 94, 95, 96, 97)}
LABEL = {"PRA": "PRA-MLE"}
ARMS = ("MLE", "K2", "PRA-MLE", "PRA-K2")
USED = set()


def seal(path):
    USED.add(path)
    return path


def js(path):
    return json.loads(seal(path).read_text())


def tab(path):
    with seal(path).open(newline="") as file:
        return list(csv.DictReader(file))


def dump(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "reports" / f"P98_{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def truth(row, key):
    if row[key] == "" and key in {"unique","novel","ALIGNN_joint","P0_joint","same_cif_sha"}:
        return False
    assert row[key] in ("True", "False"), (row["id"], key, row[key])
    return row[key] == "True"


@lru_cache
def digest(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def structural():
    rows = tab(P[96] / "data/P96_historical_8100_results.csv")
    hist = {r["id"]: r for r in js(P[95] / "manifests/history_rows.json")}
    metas = tab(P[96] / "reports/P96_model_re_evaluation.csv")
    js(P[94] / "manifests/structure_certificates.json")
    assert len(rows) == len(hist) == len({r["id"] for r in rows}) == 8100
    groups = defaultdict(list)
    for r in rows:
        old = hist[r["id"]]
        assert (int(r["seed"]), r["arm"], r["case"], int(r["index"]), r["input_sha256"]) == (
            old["seed"], old["arm"], old["case"], old["index"], hashlib.sha256(old["raw"].encode()).hexdigest())
        groups[(r["edition"], int(r["seed"]), r["arm"], r["case"])].append((r, old))
    result = []
    for m in metas:
        edition, seed, arm, case = m["edition"], int(m["seed"]), m["arm"], m["case"]
        if arm not in ARMS:
            continue
        g = groups[(edition, seed, arm, case)]
        n = len(g)
        assert n == int(m["requests"]) == (500 if edition == "93" else 300)
        metrics = {
            "requests": n,
            "native": sum(truth(r, "native") for r, _ in g),
            "native_disconnected": sum(truth(r, "native") and truth(r, "disconnected") for r, _ in g),
            "old_matrix_errors": sum(h["failure_attribution"] == "P74_ARC_RHS_MISMATCH" for _, h in g),
            "matrix_constructed": sum(truth(r, "matrix_constructed") for r, _ in g),
            "matrix_solved": sum(truth(r, "matrix_solved") for r, _ in g),
            "old_geometry_CIF": sum(truth(r, "old_full") for r, _ in g),
            "CIF_written": sum(truth(r, "geometry_endpoint") for r, _ in g),
            "qualified_CIF": sum(truth(r, "reasonable") for r, _ in g),
            "reasonable_unique": sum(truth(r, "unique") for r, _ in g),
            "common_novel_unique": sum(truth(r, "novel") for r, _ in g),
            "ALIGNN_joint": sum(truth(r, "ALIGNN_joint") for r, _ in g),
            "P0_joint": sum(truth(r, "P0_joint") for r, _ in g),
            "E2": len({r["e2_group"] for r, _ in g if truth(r, "reasonable") and r["e2_group"]}),
            "E3": sum(truth(r, "unique") for r, _ in g),
        }
        links = {"requests": "requests", "native": "graph_pass", "native_disconnected": "families",
                 "matrix_solved": "matrix_success", "old_geometry_CIF": "old_cif",
                 "CIF_written": "new_geometry_CIF", "qualified_CIF": "new_unique_CIF",
                 **{k: k for k in ("reasonable_unique","common_novel_unique","ALIGNN_joint","P0_joint","E2","E3")}}
        for a, b in links.items():
            assert metrics[a] == int(m[b]), (m["case"], a, metrics[a], m[b])
        assert all(not truth(r, "geometry_endpoint") or truth(r, "same_cif_sha") for r, _ in g)
        for k in ("CIF_written","qualified_CIF","reasonable_unique","common_novel_unique","E2","E3","ALIGNN_joint","P0_joint"):
            metrics[k+"_pct"] = 100 * metrics[k] / n
        metrics["structure_duplicate_pct"] = 100 * (metrics["qualified_CIF"] - metrics["E3"]) / metrics["qualified_CIF"]
        shapes = [h for r, h in g if truth(r, "reasonable")]
        composition = Counter(h["formula"] for h in shapes)
        metrics.update(geometry_diversity=float(m["geometry_mean"]),
                       raw_nodes=pack(Counter(str(h.get("nodes_exact","UNKNOWN")) for r,h in g)),
                       qualified_cif_nodes=pack(Counter(str(h.get("cif_natoms","UNKNOWN")) for h in shapes)),
                       composition_count=len(composition),
                       composition_entropy_nats=-sum((c/len(shapes))*math.log(c/len(shapes)) for c in composition.values()),
                       composition_histogram=pack(composition))
        metrics["new_geometry_rejections"] = metrics["CIF_written"]-metrics["qualified_CIF"]
        metrics["old_connected_no_cif"] = metrics["native"]-metrics["native_disconnected"]-metrics["old_geometry_CIF"]
        metrics["old_failure_categories"] = pack(Counter(h["failure_attribution"] for r,h in g if not truth(r,"old_full")))
        result.append(dict(cohort=f"P{edition}/P96", seed=seed, arm=arm, **metrics))
    descriptive = js(P[92] / "manifests/c0_c2_descriptive.json")["9201"]
    for arm in ARMS[:3]:
        tag = "PRA" if arm=="PRA-MLE" else arm
        base = P[92] / "runs/9201/c0/analysis"
        old = js(base / f"rows_{tag}-u2000.json")
        assert len(old)==100 and isinstance(old[0],dict)
        graph = js(base / f"graph_{tag}-u2000.json")
        n = len(old)
        summary = descriptive[tag]["C0"]["measures"]
        assert [r["request"] for r in old] == descriptive[tag]["C0"]["requests"]
        assert graph["e3_unique"] == summary["ALIGNN"]["unique"]
        result.append(dict(cohort="P92_C0_descriptive",seed=9201,arm=arm,requests=n,
                           reasonable_unique=int(summary["ALIGNN"]["unique"]),
                           common_novel_unique=int(summary["ALIGNN"]["novel"]),
                           CIF_written=sum(bool(x.get("full")) for x in old),
                           qualified_CIF=sum(bool(x.get("reasonable")) for x in old),
                           E2=graph["e2_unique"], E3=graph["e3_unique"],
                           ALIGNN_joint=int(summary["ALIGNN"]["joint"]),
                           P0_joint=int(summary["P0"]["joint"])))
    p97_cells=defaultdict(list)
    for m in tab(P[97] / "reports/P97_structure_results.csv"):
        p97_cells[int(m["seed"]),m["arm"]].append(m)
    for m in tab(P[97] / "reports/P97_per_seed_results.csv"):
        cells=p97_cells[int(m["seed"]),m["arm"]]
        assert len(cells)==4
        result.append(dict(cohort="P97_target_macro", seed=int(m["seed"]), arm=m["arm"], requests=int(m["requests"]),
                           CIF_written=sum(int(c["CIF_written"]) for c in cells),
                           E2=sum(int(c["E2"]) for c in cells), E3=sum(int(c["E3"]) for c in cells),
                           geometry_diversity=st.mean(float(c["geometry_diversity"]) for c in cells),
                           structure_duplicate_pct=st.mean(float(c["structure_duplicate_pct"]) for c in cells),
                           qualified_cif_nodes=pack({c["target"]:json.loads(c["nodes"]) for c in cells}),
                           composition_count=sum(int(c["composition_count"]) for c in cells),
                           **{k: float(m[s+"_macro"]) for k,s in (
                               ("reasonable_unique_pct","reasonable_unique_pct"),("common_novel_unique_pct","common_novel_pct"),
                               ("qualified_CIF_pct","reasonable_pct"),("ALIGNN_joint_pct","ALIGNN_joint"),("P0_joint_pct","P0_joint"))}))
    dump("seed_level_results", sorted(result,key=lambda r:(r["cohort"],r["seed"],ARMS.index(r["arm"]))))
    return result


@lru_cache
def validation(seed):
    ident = js(P[92 if seed == 9201 else 93] / f"runs/{seed}/manifests/input_identity.json")
    path = Path(ident["validation_path"])
    assert digest(path) == ident["validation_sha256"]
    return {r["group"]:r for r in js(path)}, ident["vocab"]


def pointer_arrays(seed, name):
    root = P[93] / f"manifests/references/{seed}"
    meta = js(root / f"{name}.json")
    path = seal(root / f"{name}.npz")
    assert digest(path) == meta["file_sha"] and len(set(meta["rows"])) == 128
    with np.load(path, allow_pickle=False) as saved:
        a = dict(saved)
    val, vocab = validation(seed)
    pos, idx, dec = a["position"], a["reference_index"], a["declarations"]
    loc = np.arange(len(pos))
    rows = [val[k] for k in meta["rows"]]
    role = np.array([r["roles"][p] for r,p in zip((rows[i] for i in a["structure"]),pos)])
    assert set(role) == {2,3}
    assert np.array_equal([rows[i]["ids"][p+1] for i,p in zip(a["structure"],pos)], a["target"])
    assert np.array_equal([vocab[str(x)] for x in idx], a["target"])
    assert np.array_equal(dec[loc,idx], a["declaration_position"])
    assert np.array_equal(pos-dec[loc,idx], a["gap"])
    visible = (dec >= 0) & (dec <= pos[:,None])
    assert np.array_equal(visible.sum(1),a["candidate_count"])
    node_elements = np.full(dec.shape,-1,dtype=int)
    for i, (irow, slots) in enumerate(zip(a["structure"],dec)):
        ids = rows[irow]["ids"]
        node_elements[i] = [ids[k] if k >= 0 else -1 for k in slots]
    is_gold_element = node_elements == node_elements[loc,idx,None]
    same_element = is_gold_element & visible & (np.arange(dec.shape[1])[None,:] != idx[:,None])
    occurrences = defaultdict(list)
    repeats = []
    for i,j,k,l in zip(a["structure"],idx,a["declaration_position"],pos):
        key = (int(i), int(j), int(k))
        used = occurrences[key]
        assert not used or pos[used[-1]] < l
        repeats.append(bool(used))
        used.append(len(repeats)-1)
    a.update(role=role, same_element=same_element.any(1), repeat=np.array(repeats),
             invalid=a["unaddressable"]|a["non_index"], legal_top1=a["legal_rank"]==1)
    repeat_summary = None
    if "pointer_distribution" in a:
        d = a["pointer_distribution"]
        assert np.array_equal(a["pointer_candidates"],visible) and np.all(d[~visible]==0)
        assert np.all(d>=0) and np.allclose(d.sum(1),1,atol=1e-6)
        top5 = np.argsort(-d,axis=1,kind="stable")[:,:5]
        a["pointer_top5"] = ((top5==idx[:,None]) & np.take_along_axis(visible,top5,1)).any(1)
        a["pointer_invalid_top1"] = ~visible[loc,d.argmax(1)]
        a["same_element_wrong_top1"] = same_element[loc,d.argmax(1)]
        a["pointer_gold_prob"] = d[loc,idx]
        a["pointer_gold_contribution"] = a["gate"] * d[loc,idx]
        a["vocab_gold_contribution"] = (1-a["gate"]) * a["off_probability"]
        assert np.allclose(a["pointer_gold_contribution"]+a["vocab_gold_contribution"], a["raw_probability"],atol=2e-6,rtol=3e-5)
        a["fusion_minus_off"] = a["raw_probability"]-a["off_probability"]
        a["fusion_minus_reversed"] = a["raw_probability"]-a["perm_probability"]
        repeated = [v for v in occurrences.values() if len(v)>=2]
        first = np.array([v[0] for v in repeated])
        second = np.array([v[1] for v in repeated])
        top = d.argmax(1)
        repeat_summary = dict(n=len(first),
                              pointer_first_ok=float(a["pointer_top1"][first].mean()),
                              pointer_second_ok=float(a["pointer_top1"][second].mean()),
                              pointer_both_ok=float((a["pointer_top1"][first]&a["pointer_top1"][second]).mean()),
                              pointer_same_prediction=float((top[first]==top[second]).mean()),
                              final_both_ok=float((a["top1"][first]&a["top1"][second]).mean()))
    return {k:v for k,v in a.items() if v.ndim == 1}, repeat_summary


def pointer():
    distance = ((0,32,"0–32"),(33,64,"33–64"),(65,96,"65–96"),(97,128,"97–128"),(129,415,">128"),(97,415,">96"))
    candidate = ((1,5,"1–5"),(6,10,"6–10"),(11,15,"11–15"),(16,20,"16–20"))
    fields = ("top1","top3","invalid","unaddressable","non_index","rejected","legal_top1","legal_rank",
              "raw_probability","legal_mass","legal_probability","pointer_top1","pointer_top3","pointer_top5",
              "pointer_entropy","pointer_invalid_top1","same_element_wrong_top1","gate",
              "pointer_gold_contribution","vocab_gold_contribution","off_probability",
              "fusion_minus_off","fusion_minus_reversed")
    data, selected, stability = [], [], []
    pooled = defaultdict(list)
    for seed in (9201,9301,9302,9303):
        for name in ("MLE","K2","PRA","PRA-K2"):
            if seed == 9201 and name == "PRA-K2":
                continue
            a, details = pointer_arrays(seed,name)
            if details is not None:
                stability.append(dict(seed=seed, arm=LABEL.get(name,name),
                                      stratum_type="first_second_same_node",stratum="both",**details))
            if seed >= 9301:
                pooled[name].append(a)
            selected.append((seed,name,a))
    for name, arrays in pooled.items():
        selected.append(("pooled_9301_9303",name,{k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}))
    for seed,name,a in selected:
        for kind,key,bins in (("distance","gap",distance),("candidate_count","candidate_count",candidate),
                              ("role","role",((2,2,"U"),(3,3,"V"))),
                              ("same_element","same_element",((0,0,"unique_element_among_nodes"),(1,1,"same_element_competitor"))),
                              ("repeated_reference","repeat",((0,0,"first"),(1,1,"repeat"))),
                              ("overall","gap",((0,415,"all"),))):
            for lo,hi,label in bins:
                f = (a[key]>=lo)&(a[key]<=hi)
                r = dict(seed=seed,arm=LABEL.get(name,name),stratum_type=kind,stratum=label,n=int(f.sum()))
                for k in fields:
                    v = a[k][f] if k in a else []
                    if k == "legal_rank":
                        v = v[v>0]
                    r[k] = float(np.mean(v,dtype=np.float64)) if len(v) else "NOT AVAILABLE"
                gates = a["gate"][f] if "gate" in a else []
                for q in (.1,.5,.9):
                    r[f"gate_p{round(q*100):02d}"] = float(np.quantile(gates,q)) if len(gates) else "NOT AVAILABLE"
                (data if kind=="distance" else selected_table).append(r)
    dump("pointer_distance_results",data)
    dump("pointer_candidate_analysis",selected_table+stability)


def compute(structures):
    records = []
    params = dict(zip(ARMS,(51370496,54522880,51469313,54621697)))
    for r in structures:
        if r["cohort"].startswith("P9") and r["cohort"].endswith("/P96"):
            i, seed, arm = int(r["cohort"][1:3]), r["seed"], r["arm"]
            tag = "PRA" if arm == "PRA-MLE" else arm
            path = P[i] / f"runs/{seed}/test/generation/{tag}-u2000/done.json"
            j = js(path)
            receipt = js(P[i] / f"runs/{seed}/training/{tag}/step_2000.json")
            assert receipt["step"]==2000
            checkpoint = seal(path.parents[3] / f"training/{tag}/step_2000.pt")
            assert digest(checkpoint) == j["weight_sha"]
            records.append((i,seed,arm,j["times"],r["reasonable_unique"],r["common_novel_unique"],j["peak_allocated_bytes"]))
    cases = js(P[97] / "manifests/cases.json")
    for stored in tab(P[97] / "manifests/checkpoint_admission.csv"):
        case = cases[stored["seed"]+"_"+stored["arm"]]
        path = Path(stored["checkpoint"])
        assert (str(path), digest(path), stored["passed"]) == (case["path"], case["sha256"], "True")
    p97 = defaultdict(list)
    for r in tab(P[97] / "reports/P97_structure_results.csv"):
        j = js(P[97] / f'data/analysis/{r["case"]}.json')
        assert j["counts"]["n"]==int(r["requests"])
        p97[int(r["seed"]),r["arm"]].append((j,r))
    for (seed,arm), items in p97.items():
        records.append((97,seed,arm,[v for j,_ in items for v in j["generation_blocks"]],
                       sum(round(int(r["requests"])*float(r["reasonable_unique_pct"])/100) for j,r in items),
                       sum(round(int(r["requests"])*float(r["common_novel_pct"])/100) for j,r in items),
                       max(j["peak_gpu_bytes"] for j,_ in items)))
    aggregate = defaultdict(list)
    for i,s,a,b,u,n,pk in records:
        aggregate[i,a].append((b,u,n,pk))
    for (i,a), items in aggregate.items():
        records.append((i,"pooled",a,[v for b,_,_,_ in items for v in b],
                        sum(u for _,u,_,_ in items),sum(n for _,_,n,_ in items),max(pk for _,_,_,pk in items)))
    means = []
    for i,s,a,b,u,n,pk in sorted(records,key=lambda v:(v[0],str(v[1]),ARMS.index(v[2]))):
        N = sum(x["requests"] for x in b)
        assert all(x["requests"]==20 for x in b)
        loop_wall = sum(x["wall_s"] for x in b)
        wall = sum(x["held_segment_s"] for x in b)
        amort = np.asarray([1000*x["held_segment_s"]/x["requests"] for x in b])
        p = a.startswith("PRA")
        means.append(dict(cohort=f"P{i}",seed=s,arm=a,requests=N,batches=len(b),total_training_params=params[a],
                          added_vs_MLE=params[a]-params["MLE"],pointer_params=98817 if p else 0,
                          pointer_Q_flops_per_row_step=98304 if p else 0, pointer_K_flops_per_row_step=98304 if p else 0,
                          pointer_V_flops_per_row_step=0,pointer_dot_flops=3840 if p else 0,gate_flops=1024 if p else 0,
                          cache_B=max(x["additional_cache_bytes"] for x in b),KV_B=max(x["kv_bytes"] for x in b),
                          allocated_peak_GiB=pk/2**30,wall_s=wall,decode_loop_wall_s=loop_wall,
                          CUDA_event_s=sum(x["gpu_event_s"] for x in b),
                          CPU_mask_s=sum(x["mask_cpu_s"] for x in b),CPU_update_s=sum(x["update_cpu_s"] for x in b),
                          mean_ms=1000*wall/N,p50_ms=float(np.quantile(amort,.5)),p95_ms=float(np.quantile(amort,.95)),
                          unique_count=u,common_novel_count=n,unique_per_min=60*u/wall,novel_per_min=60*n/wall,
                          unique_per_h=3600*u/wall,novel_per_h=3600*n/wall))
    dump("compute_efficiency",means)


def receipts():
    for i, path in ((92,"manifests/cuda_PRA.json"),(92,"manifests/cpu_PRA.json"),
                    (93,"manifests/active_pointer_causality_cpu.json"),(93,"manifests/git_identity.json"),
                    (93,"manifests/upstream_sha.json"),(93,"manifests/final_decision.json"),
                    (96,"manifests/P96_final_verification.json"),(96,"manifests/model_panel_summary.json"),
                    (97,"manifests/resource_ledger.json"),(97,"manifests/final_decision.json")):
        seal(P[i]/path)
    for i in (92,93,94,95,96,97):
        for section in ("reports","src","configs"):
            USED.update(p for p in (P[i]/section).glob("*") if p.is_file() and p.suffix in {".md",".csv",".py",".json",".tsv",".sh"})
    matches = []
    seal_maps = {}
    for i in (92,93,94,95,96,97):
        path = P[i]/"SHA256SUMS"
        seal_maps[P[i]] = {p.removeprefix("./"):h for h, p in (line.rstrip().split(maxsplit=1) for line in path.read_text().splitlines() if line)}
    for path in sorted(USED):
        base = next((b for b in seal_maps if path.is_relative_to(b)),None)
        prior = seal_maps[base].get(str(path.relative_to(base))) if base else None
        found = digest(path)
        matches.append((str(path.relative_to(ROOT)),found,prior or "", "MATCH" if prior==found else "MISMATCH" if prior else "NO_ENTRY"))
    with (OUT / "manifests/input_sha256.csv").open("w",newline="") as f:
        w = csv.writer(f);w.writerow(("path_relative_to_project","actual_sha256","parent_sha256","status"));w.writerows(matches)
    mismatches = [x[0] for x in matches if x[-1]=="MISMATCH"]
    print(pack(dict(count=len(matches),statuses=Counter(x[-1] for x in matches),mismatches=mismatches,
                    os=platform.platform(),numpy=np.__version__)))
    assert not mismatches


if __name__=="__main__":
    selected_table = []
    structure = structural()
    pointer()
    compute(structure)
    receipts()
