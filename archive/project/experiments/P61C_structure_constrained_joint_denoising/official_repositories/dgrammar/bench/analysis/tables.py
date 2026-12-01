import ast
import glob
import json
import os
import statistics as st

import jsonschema
import numpy as np

SP = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(SP, "..", "..", "results"))
M = f"{R}/dgrammar"
SCHEMAS = {s: json.load(open(f"{SP}/schemas_{s}.json")) for s in ("easy", "medium", "hard")}
PAT = {s: f"jsb_{s}_test_s0_t128*.jsonl" for s in ("easy", "medium", "hard")}

RUNS = {
    "Dgrammar": {"llada": {"easy": f"{M}/20260509_012748_r500_acar", "medium": f"{M}/20260509_012749_r500_acar", "hard": f"{M}/20260508_171901_r500_acar"},
                 "dream": {"easy": f"{M}/20260508_163841_dream-v0-7b_r2000_acar", "medium": f"{M}/20260508_163844_dream-v0-7b_r2000_acar", "hard": f"{M}/20260508_163851_dream-v0-7b_r2000_acar"}},
    "LAVE":     {"llada": {"easy": f"{R}/lave/20260508_110153", "medium": f"{R}/lave/20260409", "hard": f"{R}/lave/20260508_122814"},
                 "dream": {"easy": f"{R}/lave/20260508_122823_dream-v0-7b", "medium": f"{R}/lave/20260508_020711_dream-v0-7b", "hard": f"{R}/lave/20260508_122825_dream-v0-7b"}},
    "IG-CD":    {"llada": {"easy": f"{R}/igcd/20260523_141017", "medium": f"{R}/igcd/20260523_132226", "hard": f"{R}/igcd/20260523_141027"},
                 "dream": {"easy": f"{R}/igcd/20260523_161002_dream-v0-7b", "medium": f"{R}/igcd/20260523_160957_dream-v0-7b", "hard": f"{R}/igcd/20260523_161005_dream-v0-7b"}},
    "Vanilla":  {"llada": {"easy": f"{R}/vanilla/20260508_110150", "medium": f"{R}/vanilla/20260409", "hard": f"{R}/vanilla/20260508_114108"},
                 "dream": {"easy": f"{R}/vanilla/20260508_114117_dream-v0-7b", "medium": f"{R}/vanilla/20260508_104236_dream-v0-7b", "hard": f"{R}/vanilla/20260508_114126_dream-v0-7b"}},
}

fin = lambda r: r.get("autocompletion") or r.get("extracted")

def load(d, sp):
    recs = {}
    for f in glob.glob(os.path.join(d, "**", PAT[sp]), recursive=True):
        for line in open(f):
            if line.startswith("{"):
                r = json.loads(line); recs[r["instance_id"]] = r
    return recs

def classify(rec, sp):
    ex = fin(rec)
    if not ex or not str(ex).strip(): return "empty"
    try: obj = json.loads(ex)
    except Exception: return "parse"
    sch = SCHEMAS[sp].get(rec["instance_id"])
    if sch is None: return "noschema"
    try: jsonschema.validate(obj, json.loads(sch)); return "pass"
    except Exception: return "schema"

truncated = lambda e: (e.count("{")-e.count("}")+e.count("[")-e.count("]")) > 0 or e.count('"') % 2 == 1

D = {(m,b,s): load(RUNS[m][b][s], s) for m in RUNS for b in ("llada","dream") for s in ("easy","medium","hard")}
MATCH = {(b,s): set(D[("Dgrammar",b,s)]) & set(D[("LAVE",b,s)]) for b in ("llada","dream") for s in ("easy","medium","hard")}

TO = 119.0
METHODS = ("Vanilla", "IG-CD", "LAVE", "Dgrammar")
JSON_REF = f"{SP}/data/json_mode_eval_extended_ref.json"
JSON_RUNS = {
    ("llada", "Vanilla"): f"{R}/vanilla/20260509_033615",
    ("llada", "LAVE"): f"{R}/lave/20260507_212938",
    ("llada", "Dgrammar"): f"{M}/20260507_204905_jsonschema",
    ("dream", "Vanilla"): f"{R}/vanilla/20260509_033616_dream-v0-7b",
    ("dream", "LAVE"): f"{R}/lave/dream_jsonschema",
    ("dream", "Dgrammar"): f"{M}/dream_jsonschema",
}
SEED_RUNS = {1: f"{M}/20260710_015421_r500_acar", 2: f"{M}/20260710_040914_r500_acar"}
ABLATION = {
    "AR autocomplete": [
        ("Dgrammar (full)", "20260509_012749_r500_acar"),
        ("- async overlap", "20260509_144103_r500_noasync_acar"),
        ("- autocomplete", "20260509_144105_r500_noac_acar"),
        ("K_max=1", "20260509_144106_r500_b1_acar"),
        ("max_resamples=100", "20260509_144109_acar"),
        ("max_resamples=50", "20260509_145812_r50_acar"),
    ],
    "Greedy block-completion": [
        ("Dgrammar (full)", "20260507_185309_r500_full"),
        ("- async overlap", "20260507_191208_r500_noasync_full"),
        ("- autocomplete", "20260507_191209_r500_noac_full"),
        ("K_max=1", "20260507_191211_r500_b1_full"),
        ("max_resamples=100", "20260507_191213_r100_full"),
        ("max_resamples=50", "20260507_191214_r50_full"),
    ],
}


def load_dir(d):
    recs = {}
    for f in glob.glob(f"{d}/**/*.jsonl", recursive=True):
        for line in open(f):
            if line.startswith("{"):
                r = json.loads(line)
                recs[r["instance_id"]] = r
    return recs


def timing(r):
    t = r.get("timing")
    return ast.literal_eval(t) if isinstance(t, str) else (t or {})


def cell(m, b, s):
    recs = D[(m, b, s)]
    ids = sorted(set(recs) if m == "IG-CD" else set(recs) & MATCH[(b, s)])
    cls = {i: classify(recs[i], s) for i in ids}
    t = np.array([recs[i]["time_taken"] for i in ids])
    return dict(n=len(ids), sch=100 * sum(c == "pass" for c in cls.values()) / len(ids), mean=t.mean(),
                p50=np.percentile(t, 50), p90=np.percentile(t, 90), p95=np.percentile(t, 95), p99=np.percentile(t, 99),
                to=int((t >= TO).sum()), cls=cls)


def table1():
    for b in ("llada", "dream"):
        for s in ("easy", "medium", "hard"):
            for m in METHODS:
                c = cell(m, b, s)
                print(f"T1 {b:5s} {s:6s} {m:8s} n={c['n']:3d} sch={c['sch']:5.1f} mean={c['mean']:6.2f} p50={c['p50']:6.2f} "
                      f"p90={c['p90']:6.2f} p95={c['p95']:6.2f} p99={c['p99']:6.2f} to={c['to']}")
            d, l = cell("Dgrammar", b, s), cell("LAVE", b, s)
            print(f"T1 {b:5s} {s:6s} delta Dgrammar-LAVE = {d['sch'] - l['sch']:+.2f} pp")


def table2():
    for b in ("llada", "dream"):
        for s in ("easy", "medium", "hard"):
            ids = MATCH[(b, s)] & set(D[("IG-CD", b, s)]) & set(D[("Vanilla", b, s)])
            row = [100 * sum(classify(D[(m, b, s)][i], s) == "pass" for i in ids) / len(ids) for m in METHODS]
            lto = sum(D[("LAVE", b, s)][i]["time_taken"] >= TO for i in ids)
            print(f"T2 {b:5s} {s:6s} n={len(ids)} " + " ".join(f"{v:5.1f}" for v in row) + f" LAVE_timeouts={lto}")


def table3():
    ids = sorted(MATCH[("llada", "medium")])
    for block, rows in ABLATION.items():
        for label, d in rows:
            r = load_dir(f"{M}/{d}")
            t = [r[i]["time_taken"] for i in ids]
            sch = 100 * sum(classify(r[i], "medium") == "pass" for i in ids) / len(ids)
            fw = st.mean(timing(r[i]).get("forward_count", 0) for i in ids)
            sel = st.mean(timing(r[i]).get("token_select_total_ms", 0) for i in ids) / 1000
            mk = st.mean(timing(r[i]).get("mask_compute_total_ms", 0) for i in ids) / 1000
            print(f"T3 {block:24s} {label:20s} sch={sch:5.1f} mean={st.mean(t):6.2f} p95={np.percentile(t, 95):6.2f} "
                  f"forwards={fw:6.1f} select_s={sel:5.2f} mask_s={mk:5.2f}")


def table4():
    tot = tr = 0
    for b in ("llada", "dream"):
        for s in ("easy", "medium", "hard"):
            for m in ("LAVE", "Dgrammar"):
                c = cell(m, b, s)
                f = [i for i, v in c["cls"].items() if v != "pass"]
                k = {x: sum(v == x for v in c["cls"].values()) for x in ("empty", "parse", "schema")}
                t = sum(truncated(fin(D[(m, b, s)][i]) or "") for i in f if c["cls"][i] == "parse")
                print(f"T4 {b:5s} {s:6s} {m:8s} fails={len(f)} empty={k['empty']} parse={k['parse']} schema={k['schema']} truncation_signature={t}")
                if m == "Dgrammar":
                    tot += len(f)
                    tr += t
    print(f"T4 Dgrammar total fails={tot} truncation_signature={tr} ({100 * tr / tot:.1f}%)")


def json_fun(pred, ref):
    return json.dumps(json.loads(pred), indent=4) == json.dumps(json.loads(ref), indent=4)


def table5():
    ref = json.load(open(JSON_REF))
    n = len(ref)
    for (b, m), d in JSON_RUNS.items():
        r = load_dir(d)
        syn = fun = ci = 0
        for k, x in r.items():
            e = x.get("autocompletion") or x.get("extracted") or ""
            try:
                json.loads(e)
            except ValueError:
                continue
            syn += 1
            fun += json_fun(e, ref[k])
            ci += json_fun(e.lower(), ref[k].lower())
        t = np.array([x["time_taken"] for x in r.values()])
        print(f"T5 {b:5s} {m:8s} records={len(r)} n={n} syn={100 * syn / n:5.1f} fun={100 * fun / n:5.1f} "
              f"fun_ci={100 * ci / n:5.1f} mean={t.mean():5.2f} p95={np.percentile(t, 95):6.2f} timeouts={int((t >= TO).sum())}")


def table6():
    ids = sorted(MATCH[("llada", "medium")])
    T = [timing(D[("Dgrammar", "llada", "medium")][i]) for i in ids]
    mean = lambda k: st.mean(t[k] for t in T)
    fired = sum(t["autocomplete_steps"] > 0 for t in T)
    ac = [t["autocomplete_steps"] for t in T if t["autocomplete_steps"] > 0]
    tokens = sum(t["tokens_unmasked"] for t in T)
    print(f"T6 grammar_check_ms={mean('grammar_check_mean_ms'):.3f} mask_compute_ms={mean('mask_compute_mean_ms'):.2f} "
          f"mask_wait_ms={mean('mask_wait_mean_ms'):.3f} mask_saved_ms={mean('mask_time_saved_ms'):.0f} "
          f"forward_ms={mean('forward_mean_ms'):.1f} autocomplete_fired={100 * fired / len(T):.1f}%")
    print(f"T6 autocomplete tokens median={st.median(ac)} mean={st.mean(ac):.1f} max={max(ac)} "
          f"share={100 * sum(ac) / (tokens + sum(ac)):.1f}% ({sum(ac)} of {tokens + sum(ac)})")


def paired():
    ids = MATCH[("llada", "medium")]
    dg, lv = D[("Dgrammar", "llada", "medium")], D[("LAVE", "llada", "medium")]
    p = lambda d, i: classify(d[i], "medium") == "pass"
    both = sum(p(dg, i) and p(lv, i) for i in ids)
    do = sum(p(dg, i) and not p(lv, i) for i in ids)
    lo = sum(p(lv, i) and not p(dg, i) for i in ids)
    print(f"FIG2 both={both} dgr_only={do} lave_only={lo} neither={len(ids) - both - do - lo}")
    lto = [i for i in ids if lv[i]["time_taken"] >= TO]
    ok = [i for i in lto if p(dg, i)]
    print(f"FIG2 LAVE_timeouts={len(lto)} Dgr_valid_on_them={len(ok)} Dgr_median_s={st.median(dg[i]['time_taken'] for i in lto):.1f}")
    lonly = [i for i in ids if p(lv, i) and not p(dg, i)]
    print(f"FIG2 LAVE_only n={len(lonly)} LAVE_mean_s={st.mean(lv[i]['time_taken'] for i in lonly):.1f} max={max(lv[i]['time_taken'] for i in lonly):.1f}")
    lr = [lv[i]["resamples"] for i in ids]
    dr = [dg[i]["resamples"] for i in ids]
    ks = [timing(dg[i])["avg_batch_size"] for i in ids]
    print(f"FIG3 LAVE retries median={st.median(lr)} mean={st.mean(lr):.0f} max={max(lr)} | Dgr remasks median={st.median(dr)} zero={100 * sum(x == 0 for x in dr) / len(dr):.1f}%")
    print(f"FIG4 mean_K={st.mean(ks):.2f} median_K={st.median(ks):.2f} min_K={min(ks):.2f} below_1.5={sum(k < 1.5 for k in ks)}")


def seeds():
    ids = MATCH[("llada", "medium")]
    runs = {0: D[("Dgrammar", "llada", "medium")], **{k: load_dir(d) for k, d in SEED_RUNS.items()}}
    res = {k: {i: classify(r[i], "medium") == "pass" for i in ids} for k, r in runs.items()}
    vals = [100 * sum(v.values()) / len(v) for v in res.values()]
    flips = sum(len({res[0][i], res[1][i], res[2][i]}) > 1 for i in ids)
    fw = [st.mean(timing(r[i]).get("forward_count", 0) for i in ids) for r in runs.values()]
    lat = [st.mean(r[i]["time_taken"] for i in ids) for r in runs.values()]
    print(f"SEED sch={['%.1f' % v for v in vals]} mean={st.mean(vals):.1f} sample_sd={st.stdev(vals):.2f} flips={100 * flips / len(ids):.1f}% "
          f"forwards={['%.1f' % f for f in fw]} mean_latency={['%.2f' % l for l in lat]}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    paired()
    seeds()
