"""Read sealed endpoint evidence, with no model or evaluator imports."""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import socket
import statistics as stats
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent.parent
P = {i: next(OUT.parent.glob(f"P{i}_*")) for i in (79, 82, 86, 92, 93, 96, 97, 98)}
SEEDS = (9301, 9302, 9303)
ARMS = ("MLE", "K2", "PRA", "PRA-K2")
NA = "NOT AVAILABLE"
BLOCK = "BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS"
CFG = json.loads((OUT / "manifests/analysis_config.json").read_text())
INPUT = {}
INV = []
PTR = ("pointer_candidates", "pointer_distribution", "pointer_top1", "pointer_top3", "pointer_entropy",
       "pointer_norm", "pair_cos", "gate", "off_probability", "perm_probability")
BASE = ("structure", "position", "target", "reference_index", "declaration_position", "gap", "candidate_count",
        "declarations", "C2_legal", "top1", "top3", "unaddressable", "non_index", "rejected",
        "raw_probability", "legal_mass", "legal_rank", "legal_probability", "swapped_nll")
TOL = CFG["numerical_tolerances"]


def label(a):
    return "PRA-MLE" if a == "PRA" else a


def require(test, info):
    if not test:
        raise ValueError(info)


@lru_cache
def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache
def seal_for(directory):
    return {name.removeprefix("./"): h for h, name in
            (line.split(maxsplit=1) for line in (directory/"SHA256SUMS").read_text().splitlines() if line)}


def tracked(path, expected=None):
    digest = file_sha(path)
    edition = next((i for i in (92,93,96,97,98) if path.is_relative_to(P[i])), None)
    parent_hash = seal_for(P[edition]).get(str(path.relative_to(P[edition]))) if edition else None
    if parent_hash:
        require(digest == parent_hash, f"Parent seal mismatch: {path}")
    if expected is not None:
        require(digest == expected, f"Identity mismatch: {path}")
    old = INPUT.get(path)
    INPUT[path] = dict(path=str(path.relative_to(ROOT)), sha256=digest,
                       historical_expected_sha256=parent_hash or expected or
                       (old["historical_expected_sha256"] if old else ""),
                       status="PARENT_MATCH" if parent_hash else
                        "IDENTITY_MATCH" if expected else (old["status"] if old else "HASH_RECORDED"))
    return path


def js(path, expected=None):
    return json.loads(tracked(path, expected).read_text())


def save_table(name, rows, sub="reports", prefix="P99_"):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = OUT/sub/(prefix+name+".csv")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def json_out(name, data):
    (OUT/"manifests"/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


@lru_cache
def identity(seed):
    run = P[92 if seed==9201 else 93]/f"runs/{seed}"
    x = js(run/"manifests/input_identity.json")
    vocab = x["vocab"]
    require(len(vocab)==183 and set(vocab.values())==set(range(183)), "vocabulary identity")
    val = js(Path(x["validation_path"]), x["validation_sha256"])
    require(len(val)==len({r["group"] for r in val}), "duplicated validation group")
    choose = js(run/"manifests/test_owners.json")
    cases = js(run/"test/configs/cases.json")
    if seed==9201:
        choose = choose["selected"]
    return vocab, {r["group"]:r for r in val}, choose, cases


def inventory(path, cohort, code, seed, rows=None, kind="", **fields):
    meta = INPUT[path]
    st = path.stat()
    INV.append(dict(cohort=cohort, arm=label(code), seed=seed, kind=kind, n_rows=rows,
                    bytes=st.st_size, mtime_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(st.st_mtime)),
                    saved_time_evidence="file mtime; capture UTC not separately stored",
                    **meta, **fields))


def load_case(seed, arm):
    cohort = "P92" if seed==9201 else "P93"
    vocab, validation, choices, cases = identity(seed)
    raw = P[93]/f"manifests/references/{seed}/{arm}"
    meta_path = raw.with_suffix(".json")
    archive_path = raw.with_suffix(".npz")
    m = js(meta_path)
    spec = cases[choices[arm]]
    require((m["seed"], m["arm"], m["weight_sha"])==(seed,arm,spec["sha256"]), str(raw))
    weight = tracked(Path(spec["path"]), spec["sha256"])
    with np.load(tracked(archive_path, m["file_sha"]), allow_pickle=False) as f:
        a = dict(f)
    keys = set(a)
    expect = set(BASE) | (set(PTR) if arm.startswith("PRA") else set())
    require(keys == expect, (str(raw), keys^expect))
    n = len(a["position"])
    fields = {k: [str(v.dtype), list(v.shape)] for k,v in a.items()}
    require(all(v.shape[0]==n for v in a.values()) and n==m["reference_population"], "size mismatch")
    require(all(np.isfinite(v).all() for v in a.values()), "nonfinite archived scalar or pointer distribution")
    require(a["C2_legal"].shape==(n,len(vocab)) and a["declarations"].shape==(n,20), "array width")
    require(len(m["rows"])==len(set(m["rows"]))==128, "reference groups")
    u = [validation[g] for g in m["rows"]]
    expected = [(j,t) for j,row in enumerate(u) for t,role in enumerate(row["roles"]) if role in (2,3)]
    require(len(expected)==n and np.array_equal(expected, np.column_stack((a["structure"],a["position"]))),
            "missing, duplicate or reordered endpoint positions")
    idx, dec, pos, row_id = (a[k] for k in ("reference_index", "declarations", "position", "structure"))
    s = np.arange(n)
    require(np.all((idx>=0)&(idx<20)), "target node outside universe")
    node_ids = np.array([vocab[str(j)] for j in range(20)])
    require(len(set(node_ids))==20, "non-injective node/token map")
    require(np.array_equal(node_ids[idx],a["target"]), "endpoint to token mismatch")
    require(np.array_equal([u[j]["ids"][t+1] for j,t in expected],a["target"]), "teacher target mismatch")
    require(np.array_equal(dec[s,idx],a["declaration_position"]) and np.array_equal(a["gap"],pos-dec[s,idx]), "decl distance")
    roles = np.array([u[j]["roles"][t] for j,t in expected])
    visible = (dec>=0)&(dec<=pos[:,None])
    require(visible[s,idx].all() and np.array_equal(visible.sum(1),a["candidate_count"]), "pointer visibility")
    # Replay node declarations from the consumed prefix only. The archive can hold future
    # slots as metadata, but they never contribute to the candidate matrix or ID audit.
    visible_counts, edges_done, elem = [], [], np.full(dec.shape, -1, dtype=int)
    prefix_features = []
    for row in u:
        rr = np.asarray(row["roles"])
        prefix_features.append((np.cumsum(rr==4),np.flatnonzero(rr==1)+1))
    for i,(j,t) in enumerate(expected):
        edge,decl = prefix_features[j]
        seen = decl[decl<=t]
        require(np.array_equal(seen,dec[i,visible[i]]), "prefix declaration mismatch")
        visible_counts.append(len(seen))
        edges_done.append(int(edge[t-1]) if t>0 else 0)
        elem[i,visible[i]] = [u[j]["ids"][k] for k in seen]

    legal = a["C2_legal"]
    endpoints = legal[:,node_ids]
    require(not np.any(endpoints & ~visible), "C2 endpoint targets future slot")
    full_is_endpoint = legal.sum(1)==endpoints.sum(1)
    gold_legal = endpoints[s,idx]
    require(np.array_equal(gold_legal,a["legal_rank"]>0), "legal target flag/rank mismatch")
    require(np.allclose(a["legal_probability"][gold_legal],
                       (a["raw_probability"]/np.maximum(a["legal_mass"],1e-100))[gold_legal],
                       atol=TOL["archive_softmax_atol"],rtol=TOL["archive_relative"]), "saved C2 conditional gold")
    same_element = (elem==elem[s,idx,None]) & visible & (np.arange(20)[None,:]!=idx[:,None])
    prob = {"role":roles,"structure":row_id,"target":a["target"],"reference_index":idx,
            "position":pos,"declarations":dec,"node_count":np.array(visible_counts),"edge_count":np.array(edges_done),
            "gap":a["gap"],"n_legal_endpoints":endpoints.sum(1),"full_is_endpoint":full_is_endpoint,
            "gold_legal":gold_legal,"mask":legal,"endpoint_mask":endpoints,"same_element":same_element.any(1),
            "gold_in_visible":visible[s,idx],"pred_top1":a["top1"],"saved_legal_top1":a["legal_rank"]==1,
            "saved_rank":a["legal_rank"],"gold_raw_reported":a["raw_probability"],"reported_mass_full_L":a["legal_mass"]}
    if "pointer_distribution" in a:
        ptr = a["pointer_distribution"].astype(float)
        gate = a["gate"].astype(float)
        require(np.array_equal(a["pointer_candidates"],visible) and np.all(ptr[~visible]==0),
                "pointer outside archived visibility")
        require(np.all(ptr>=0) and np.allclose(ptr.sum(1),1,rtol=0,atol=TOL["archive_softmax_atol"]), "pointer norms")
        require(np.all((gate>=0)&(gate<=1)), "nonprobable gate")
        cov = (ptr*endpoints).sum(1)
        require(np.allclose((1-gate)*a["off_probability"]+gate*ptr[s,idx],a["raw_probability"],
                            atol=TOL["archive_softmax_atol"],rtol=TOL["archive_relative"]), "gold-mix mismatch")
        denom = 1-gate
        safe = denom>=TOL["mass_min_one_minus_gate"]
        mass_L = np.divide(a["legal_mass"]-gate*cov,denom,out=np.full(n,np.nan),where=safe)
        limit = TOL["mass_absolute_atol"]/np.maximum(denom,TOL["mass_min_one_minus_gate"])
        require(np.all((mass_L[safe]>=-limit[safe])&(mass_L[safe]<=1+limit[safe])), "mass inversion outside tolerances")
        f = full_is_endpoint & safe
        require(np.all(a["off_probability"][f & gold_legal]<=mass_L[f & gold_legal]+limit[f & gold_legal]),
                "word target exceeds legal mass")
        restricted = np.divide(ptr*endpoints,cov[:,None],out=np.zeros_like(ptr),where=cov[:,None]>0)
        good = (cov>0)&gold_legal
        require(np.allclose(restricted[cov>0].sum(1),1,atol=1e-12,rtol=0), "restriction did not normalize")
        order = restricted.argmax(1)
        true = restricted[s,idx]
        rank = 1+(restricted>true[:,None]).sum(1)
        raw_rank = 1+(ptr>ptr[s,idx,None]).sum(1)
        raw_choice = ptr.argmax(1)
        confidence = restricted.max(1)
        require(np.array_equal(a["pointer_top1"],raw_choice==idx), "archived bare Top-1 mismatch")
        require(np.all(visible[s,raw_choice]), "bare pointer argmax outside visible")
        entropy = np.zeros_like(restricted)
        np.log(restricted,where=restricted>0,out=entropy)
        prob.update(gate=gate,pointer_coverage=cov,pointer_cond_true=true,
                    pointer_raw_top1=a["pointer_top1"],pointer_raw_rank=raw_rank,
                    pointer_top1=order==idx,pointer_rank=rank,pointer_confidence=confidence,
                    pointer_brier=(restricted**2).sum(1)+1-2*true,pointer_entropy=-(restricted*entropy).sum(1),
                    pointer_tied=(restricted==confidence[:,None]).sum(1)>1, pointer_missing=(cov==0),
                    same_element_wrong=same_element[s,raw_choice],numeric_gate_excluded=~safe,
                    mass_clip_high=safe&(mass_L>1),mass_clip_low=safe&(mass_L<0),
                    mass_full_L=np.clip(mass_L,0,1),base_gold=a["off_probability"].astype(float),
                    pointer_eligible=good)
    else:
        prob.update(mass_full_L=a["legal_mass"].astype(float),base_gold=a["raw_probability"].astype(float),
                    numeric_gate_excluded=np.zeros(n,dtype=bool),mass_clip_high=np.zeros(n,dtype=bool),
                    mass_clip_low=np.zeros(n,dtype=bool))
    mass = np.where(full_is_endpoint,prob["mass_full_L"],np.nan)
    prob["mass"] = mass
    prob["mass_lower"] = np.where(full_is_endpoint,mass,np.where(gold_legal,prob["base_gold"],0))
    prob["mass_upper"] = np.where(full_is_endpoint,mass,prob["mass_full_L"])
    vgood = (mass>0)&gold_legal
    qq = np.divide(prob["base_gold"],mass,out=np.full(n,np.nan),where=vgood)
    require(not np.any(qq[vgood]>1.0001), "derived conditional gold outside tolerance")
    prob["vocab_cond_gold"] = np.minimum(1,qq)
    prob["vocab_eligible"] = vgood
    require(len(archive_path.read_bytes())==archive_path.stat().st_size, "short archive read")
    inventory(meta_path,cohort,arm,seed,n,kind="reference_metadata",schema="JSON; logical P93 diagnostics93 layout",
              checkpoint_sha256=spec["sha256"],record_id="128 held-out structure groups",duplicates=0,truncation="none")
    inventory(archive_path,cohort,arm,seed,n,kind="endpoint_archive",schema=json.dumps(fields,sort_keys=True),
              checkpoint_sha256=spec["sha256"],record_id="(structure group ID, causal token position)",duplicates=0,truncation="none",
              vocabulary_logits=NA,pointer_scores=NA,pointer_distribution="FULL_20_SLOT" if arm.startswith("PRA") else "N/A",
              gate="POST_SIGMOID" if arm.startswith("PRA") else "N/A",fusion_logits=NA)
    inventory(weight,cohort,arm,seed,None,kind="checkpoint_hash_only",schema="weights never loaded/deserialized",
              checkpoint_sha256=spec["sha256"])
    return dict(cohort=cohort,seed=seed,arm=arm,rows=m["rows"],pos=prob,vocab=vocab,
                meta_source=str(meta_path.relative_to(ROOT)),archive_source=str(archive_path.relative_to(ROOT)))


def auxiliary_files(cases):
    sources = {
        92: ("src/models92.py","src/heldout.py","reports/P92_final_decision.md"),
        93: ("src/diagnostics93.py","reports/P93_protocol.md","reports/P93_generation_results.md",
             "reports/P93_long_range_reference_analysis.md","reports/P93_factorial_interaction_analysis.md",
             "reports/P93_architecture_and_causality_validation.md"),
        96: ("reports/P96_historical_model_re_evaluation.md", "reports/P96_final_decision.md"),
        97: ("src/swap97.py","manifests/sampling_contract.json","reports/P97_condition_swap.csv","reports/P97_final_decision.md"),
        98: ("reports/P98_pra_algorithm_source_audit.md","reports/P98_pra_algorithm_equations.md",
             "reports/P98_mechanism_novelty_comparison.md","reports/P98_pointer_functional_analysis.md",
             "reports/P98_compute_value_analysis.md","reports/P98_next_algorithm_recommendation.md","reports/P98_final_decision.md")
    }
    for i, names in sources.items():
        for path in names:
            tracked(P[i]/path)
    tracked(P[86]/"src/probability86.py")
    tracked(P[82]/"src/diagnose82.py")
    sampled = js(P[97]/"manifests/cases.json")
    for key,spec in sampled.items():
        seed,arm = key.split("_",1)
        p = P[97]/f"data/condition_swap/{key}.json"
        rec = js(p)
        require(rec["checkpoint"]==file_sha(Path(spec["path"]))==spec["sha256"], f"P97 SHA {key}")
        val = rec["result"]
        require(set(val)=={"validation","test"}, "condition swap splits")
        for v in val.values():
            require(len(v)==len({r["group"] for r in v})==238, "P97 duplicate/missing")
        inventory(p,"P97",arm,seed,476,kind="condition_swap_summary",schema="per-group role counts, aggregate NLL/accuracy",
                  checkpoint_sha256=spec["sha256"],record_id="(split, group); no position arrays",duplicates=0,
                  truncation="complete aggregate, raw tensors not serialized",vocabulary_logits=NA,pointer_scores=NA,
                  pointer_distribution=NA,gate=NA,fusion_logits=NA)
    found = {}
    for i in (92,93,97):
        names = seal_for(P[i])
        probable = [x for x in names if re.search(r"logit|pointer|gate|\.npz$|\.npy$|\.safetensors$|\.h5$|\.pt$",x,re.I)]
        scan = []
        for x in probable:
            path=P[i]/x
            if path.suffix==".npz":
                with np.load(path,allow_pickle=False) as f:
                    source=sorted(f.files)
                if x.startswith("manifests/references/"):
                    classification="ENDPOINT_ARCHIVE"
                else:
                    classification="OTHER_ARCHIVE"
                scan.append(dict(path=x,classification=classification,keys=source))
            else:
                scan.append(dict(path=x,classification="NAME_MATCH_ONLY"))
        found[f"P{i}"]=dict(scanned_seal_entries=len(names),matching_filename_entries=len(probable),
                            writer_paths=tuple(x for x in sources[i] if x.startswith("src")),files=scan)
    json_out("archive_search_evidence.json",found)
    for seed in (9201,*SEEDS):
        directory = P[92 if seed==9201 else 93]/f"runs/{seed}"
        path = directory/"manifests/input_identity.json"
        inventoried = js(path)
        inventory(path,"P92" if seed==9201 else "P93","ALL",seed,kind="identity",
                  schema="vocabulary and held-out validation source SHA",record_id="source group dictionary")
    val = Path(js(P[93]/"runs/9301/manifests/input_identity.json")["validation_path"])
    inventory(val,"P93+P92","ALL","ALL",len(js(val)),kind="reference_prefix_source",
              schema="group IDs plus token/role arrays and conditions",record_id="structure group ID")
    return found


def numeric(vals):
    if not len(vals):
        return NA
    return float(np.mean(vals,dtype=np.float64))


def average(a, key, sel):
    return numeric(a[key][sel]) if key in a else NA


def nll(p):
    if not len(p):
        return NA
    if np.any(p==0):
        return "INF"
    return float(-np.log(p).mean())


def mass_stats(a, sel):
    included = sel & np.isfinite(a["mass"])
    n = int(included.sum())
    m = a["mass"][included]
    l = a["mass_lower"]; h = a["mass_upper"]
    bounded = sel & ~included & np.isfinite(l) & np.isfinite(h)
    return dict(n_positions=int(sel.sum()),n_gold_c2_excluded=int((sel&~a["gold_legal"]).sum()),
                n_nonendpoint_legal=int((sel&~a["full_is_endpoint"]).sum()),
                n_gate_illconditioned=int((sel&a["numeric_gate_excluded"]).sum()),
                n_clip_gt1=int((sel&a["mass_clip_high"]).sum()),n_clip_lt0=int((sel&a["mass_clip_low"]).sum()),
                n_M_identified=n,n_only_bounds=int(bounded.sum()),
                mean_bound_low=average(a,"mass_lower",bounded),mean_bound_high=average(a,"mass_upper",bounded),
                M_mean=numeric(m),M_sd=float(np.std(m,ddof=1)) if n>1 else NA,
                **{f"M_{s}":float(np.quantile(m,p)) if n else NA for s,p in
                   (("P5",.05),("P25",.25),("P50",.5),("P75",.75),("P95",.95))},
                M_min=float(m.min()) if n else NA,M_max=float(m.max()) if n else NA,
                full_C2_vocab_mass_mean=numeric(a["mass_full_L"][sel & np.isfinite(a["mass_full_L"])]),
                archived_fused_or_vocab_C2_mass=average(a,"reported_mass_full_L",sel))


def ranking(a, sel, method):
    # For fair mappable comparison, report metrics on the same identified V/A-only rows.
    vg = sel & a["vocab_eligible"]
    pg = sel & a.get("pointer_eligible",np.zeros(len(sel),bool))
    paired = vg & pg
    observed = sel & a["gold_legal"]
    has_ptr = "pointer_eligible" in a
    row = dict(vocab_cond_n=int(vg.sum()),pointer_cond_n=int(pg.sum()) if has_ptr else NA,
               matched_vocab_pointer_n=int(paired.sum()) if has_ptr else NA,
               vocab_cond_true_nll=nll(a["vocab_cond_gold"][vg]),
               vocab_cond_true_nll_matched=nll(a["vocab_cond_gold"][paired]),
               pointer_cond_true_nll=nll(a["pointer_cond_true"][pg]) if has_ptr else NA,
               pointer_cond_true_nll_matched=nll(a["pointer_cond_true"][paired]) if has_ptr else NA,
               bare_pointer_visible_top1=average(a,"pointer_raw_top1",sel),
               pointer_coverage=average(a,"pointer_coverage",sel),
               pointer_condition_brier=average(a,"pointer_brier",pg),
               pointer_condition_entropy=average(a,"pointer_entropy",pg),
               pointer_condition_mean_confidence=average(a,"pointer_confidence",pg),
               pointer_condition_ties=int((a["pointer_tied"]&pg).sum()) if has_ptr else NA,
               pointer_condition_gold_zero_n=int((pg&(a["pointer_cond_true"]==0)).sum()) if has_ptr else NA,
               pointer_c2_fallback_n=int((sel&a["pointer_missing"]).sum()) if has_ptr else NA,
               archived_head_all_vocab_top1=average(a,"pred_top1",sel),
               archived_head_full_C2_top1=average(a,"saved_legal_top1",observed),
               vocab_cond_entropy=NA,vocab_cond_brier=NA,vocab_cond_confidence=NA,
               fixed_mass_top1=NA,fixed_mass_nll=NA)
    for k in (1,3,5,10):
        row[f"vocab_cond_top{k}"] = numeric(a["saved_rank"][vg]<=k) if not has_ptr else NA
        row[f"pointer_cond_top{k}"] = (average(a,"pointer_top1",pg) if k==1 else
                numeric((a["pointer_rank"][pg]<=k)&(a["pointer_cond_true"][pg]>0))) if has_ptr else NA
    if has_ptr:
        r = a["pointer_rank"][pg]
        row["pointer_node_mrr"] = numeric(np.where(a["pointer_cond_true"][pg]>0,1/r,0))
        row["pointer_token_mrr"] = row["pointer_node_mrr"]
        row["vocab_node_mrr"] = row["vocab_token_mrr"] = NA
    else:
        row["vocab_node_mrr"] = row["vocab_token_mrr"] = numeric(1/a["saved_rank"][vg])
        row["pointer_node_mrr"] = row["pointer_token_mrr"] = NA
    return row


def filters(a, kind):
    if kind=="role":
        return [("U",a["role"]==2),("V",a["role"]==3)]
    if kind=="scope":
        return [("ALL",np.ones(len(a["role"]),bool)),("A=L",a["full_is_endpoint"]),("A⊂L",~a["full_is_endpoint"])]
    if kind=="same_element":
        return [("gold_element_unique",~a["same_element"]),("same_element_competitor",a["same_element"])]
    if kind=="role_scope":
        return [(r+" "+s,p&q) for r,p in filters(a,"role") for s,q in filters(a,"scope")[1:]]
    bins,key = {"distance":(CFG["distance_bins"],"gap"),"candidates":(CFG["visible_node_bins"],"node_count"),
                "completed_edges":(CFG["completed_edge_bins"],"edge_count")}[kind]
    return [(f"{lo}–{hi}" if i<len(bins)-1 or kind!="distance" else ">128",(a[key]>=lo)&(a[key]<=hi))
            for i,(lo,hi) in enumerate(bins)]


def band(case, scopes):
    a = case["pos"]
    basis = {k:case[k] for k in ("cohort","seed")}
    for kind in scopes:
        for name,sel in filters(a,kind):
            yield dict(**basis,arm=label(case["arm"]),stratum_type=kind,stratum=name,
                       **mass_stats(a,sel),**ranking(a,sel,case["arm"]))


def regressions(cases):
    maps = []
    for seeds in (9201,*SEEDS):
        run = [c for c in cases if c["seed"]==seeds]
        for c in run:
            require(c["rows"]==run[0]["rows"], "arms do not share structure roster")
            for key in ("structure","position","target","reference_index","role","gap","mask","node_count"):
                require(np.array_equal(c["pos"][key],run[0]["pos"][key]), f"mismatched arms {key}")
        maps.append(dict(seed=seeds, reference_groups=len(run[0]["rows"]),
                         endpoints=len(run[0]["pos"]["structure"]),file_count=len(run)))
    return maps


def id_stats(cases):
    for case in cases:
        a = case["pos"]
        for kind in ("scope","role","same_element"):
            for name,sel in filters(a,kind):
                has_ptr = "pointer_eligible" in a
                pg = sel & a.get("pointer_eligible",np.zeros(len(sel),bool))
                node_correct = int((pg&a["pointer_top1"]).sum()) if has_ptr else NA
                yield dict(cohort=case["cohort"],seed=case["seed"],arm=label(case["arm"]),
                           stratum_type=kind,stratum=name,n=int(sel.sum()),
                           gold_id_visible=int((sel&a["gold_in_visible"]).sum()),
                           C2_gold_excluded=int((sel&~a["gold_legal"]).sum()),slot_token_collision_n=0,
                           candidate_missing_gold_n=0 if has_ptr else NA,
                           correct_token_wrong_ID_n=0 if has_ptr else NA,
                           pointer_empty_legal_n=int((sel&a["pointer_missing"]).sum()) if has_ptr else NA,
                           correct_endpoint_token_n=node_correct,correct_node_ID_n=node_correct,
                           wrong_endpoint_token_n=int(pg.sum())-node_correct if has_ptr else NA,
                           eligible_n=int(pg.sum()) if has_ptr else NA,
                           bare_wrong_same_element_n=int((sel&a["same_element_wrong"]).sum()) if has_ptr else NA)


def reliability(pooled):
    bins = []
    for case in pooled:
        a = case["pos"]
        if "pointer_eligible" not in a:
            continue
        for role,flag in [("ALL",np.ones(len(a["role"]),bool)),*filters(a,"role"),*filters(a,"distance")]:
            use = flag & a["pointer_eligible"]
            n = int(use.sum())
            ece = 0.
            rows = []
            for b in range(10):
                conf = a["pointer_confidence"]
                which = use & (conf>=b/10) & ((conf<(b+1)/10) if b<9 else (conf<=1))
                m = int(which.sum())
                cv, acc = average(a,"pointer_confidence",which),average(a,"pointer_top1",which)
                if m:
                    ece += abs(cv-acc)*m/n
                rows.append(dict(arm=label(case["arm"]),stratum=role,confidence_bin=b,
                                 left=b/10,right=(b+1)/10,n=m,top1=acc,mean_confidence=cv))
            for row in rows:
                row["ECE10_for_stratum"] = ece if n>=1000 else NA
            bins.extend(rows)
    return bins


def pooled_case(cases, arm):
    r = [c for c in cases if c["seed"] in SEEDS and c["arm"]==arm]
    vals = {k:np.concatenate([c["pos"][k] for c in r]) for k in r[0]["pos"] if k not in ("mask","endpoint_mask","declarations")}
    return dict(cohort="P93_pooled_descriptive",seed="pooled",arm=arm,pos=vals)


def paired_seed(cases):
    contrasts=(("PRA","MLE"),("PRA-K2","K2"),("K2","MLE"),("PRA-K2","PRA"))
    result=[]
    for left,right in contrasts:
        for r,mask_value in (("V",3),("U",2)):
            for metric,key in (("M","mass"),("vocab_cond_NLL","vocab_cond_gold")):
                effects=[]
                for seed in SEEDS:
                    models = {c["arm"]:c["pos"] for c in cases if c["seed"]==seed}
                    a,b = models[left],models[right]
                    f=(a["role"]==mask_value)&np.isfinite(a[key])&np.isfinite(b[key])
                    m=int(f.sum())
                    aa,bb=a[key][f],b[key][f]
                    if metric=="vocab_cond_NLL":
                        da,db = nll(aa),nll(bb)
                    else:
                        da,db=numeric(aa),numeric(bb)
                    d=da-db if isinstance(da,float) and isinstance(db,float) else NA
                    effects.append(d)
                    result.append(dict(contrast=label(left)+"−"+label(right),seed=seed,role=r,
                                       metric=metric,paired_positions=m,value_left=da,value_right=db,
                                       delta_left_minus_right=d))
                valid = [e for e in effects if isinstance(e,float)]
                mu=numeric(valid)
                sd=stats.stdev(valid) if len(valid)==3 else NA
                h=4.302652729696142*sd/math.sqrt(3) if len(valid)==3 else NA
                result.append(dict(contrast=label(left)+"−"+label(right),seed="equal_seed_summary",role=r,
                                   metric=metric,delta_left_minus_right=mu,seed_SD=sd,n_seeds=len(valid),
                                   seed_CI_low=mu-h if len(valid)==3 else NA,seed_CI_high=mu+h if len(valid)==3 else NA))
    return result


def write_mapping(cases):
    path = OUT/"manifests/endpoint_identity_mapping.csv.gz"
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(("cohort","training_seed","model_arm","structure_group_ID","token_position",
                        "target_node_ID","target_token_ID","target_declaration_position","causal_declared_slots",
                        "legal_endpoint_slots","full_C2_is_endpoint_only","target_in_C2","archive_source"))
            for c in cases:
                a=c["pos"]
                for i,(j,t) in enumerate(zip(a["structure"],a["position"],strict=True)):
                    dec=a["declarations"][i]
                    idx=a["reference_index"][i]
                    visible=np.flatnonzero((dec>=0)&(dec<=t))
                    w.writerow((c["cohort"],c["seed"],label(c["arm"]),c["rows"][j],t,idx,a["target"][i],dec[idx],
                                ";".join(map(str,visible)), ";".join(map(str,np.flatnonzero(a["endpoint_mask"][i]))),
                                int(a["full_is_endpoint"][i]),int(a["gold_legal"][i]),c["archive_source"]))


def main():
    started = time.monotonic()
    require(socket.gethostname()==CFG["analysis_host_required"],"not the user-specified analysis host")
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CUDA visibility must be empty")
    cases=[load_case(seed,a) for seed in (9201,*SEEDS) for a in ARMS if not (seed==9201 and a=="PRA-K2")]
    maps=regressions(cases)
    auxiliary_files(cases)
    # None of the archives contain all vocabulary logits. Both contractual levels require them.
    require(all("vocabulary_logits" not in c["pos"] for c in cases),"re-audit data admission")
    json_out("admission.json",dict(status=BLOCK,contractual_level="LEVEL C",entries=maps,
                                  reason="Full vocabulary logits/distribution and full fusion logits absent; named scalar fields and full pointer distribution verified",
                                  stage2_calibration_run=False,stage3_alpha_selection_run=False,synthetic_artifact_replacement=False))
    pooled=[pooled_case(cases,a) for a in ARMS]
    data=cases+pooled
    mass=[r for c in data for r in band(c,("scope","role","role_scope","completed_edges"))]
    main=[r for c in data for r in band(c,("scope","role"))]
    save_table("offline_artifact_inventory",INV)
    save_table("legal_mass_results",mass)
    save_table("pointer_mapping_results",list(id_stats(data)))
    save_table("endpoint_ranking_results",main)
    save_table("distance_stratification",[r for c in data for r in band(c,("distance",))])
    save_table("candidate_count_stratification",[r for c in data for r in band(c,("candidates",))])
    save_table("seed_level_results",paired_seed(cases))
    save_table("alpha_sensitivity",[dict(arm=label(arm),alpha=a,
                   stage=("archived_baseline_only" if a==0 else "archived_pointer_only" if a==1 else "counterfactual"),
                   tuning_status="NOT_RUN",heldout_status="NOT_RUN",fixed_mass_top1=NA,fixed_mass_topk=NA,
                   fixed_mass_MRR=NA,fixed_mass_NLL=NA,reason=BLOCK,
                   archive_metrics="See endpoint_ranking_results.csv for identifiable fields") for arm in ARMS for a in CFG["ablations_if_admitted"]
                   if a==0 or arm.startswith("PRA")])
    save_table("endpoint_calibration",reliability(pooled))
    write_mapping(cases)
    save_table("input_sha256",list(INPUT.values()),sub="manifests",prefix="")
    json_out("runtime.json",dict(host=socket.gethostname(),wall_s=time.monotonic()-started,
                                process_CPU_s=time.process_time(),python=platform.python_version(),
                                numpy=np.__version__,gpu_hours=0,model_loads=0,model_forwards=0,
                                synthesis=0,files_hashed=len(INPUT),calibration_experiments=0))
    print(BLOCK, len(cases), json.dumps(maps), flush=True)


if __name__=="__main__":
    main()
