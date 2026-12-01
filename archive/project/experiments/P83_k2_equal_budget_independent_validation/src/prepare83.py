"""Audit used P82 artifacts, prepare benchmark prompts, freeze formal panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import shutil
from core83 import *
from data45 import START, START_SHA, STOI
from core82 import P79, P81
from panels82 import occupied_seed_values

def prepare():
    seal = P82 / "SHA256SUMS"
    hashes = {f.removeprefix("./"): h for h, f in (line.split("  ", 1) for line in seal.read_text().splitlines())}
    needed = {"manifests/data_and_targets.json", "logs/gpu_budget.json", "configs/authorization.json",
              "manifests/heldout_NLL_and_token_sensitivity.json", "manifests/common_reference.json",
              "manifests/composition_ridge_identity.json", "manifests/P81_supervised_data_manifest.csv",
              "manifests/P81_nested_splits.json"}
    cases = {b: {} for b in PHASES}
    for b, stem in SNAPSHOTS.items():
        for seed in SEEDS:
            needed.update({f"manifests/D20000_seed{seed}_tape.npy", f"manifests/D20000_seed{seed}_training_lock.json"})
            for method, prefix in (("MLE", "A3"), ("K2", "A4")):
                name, arm = case_name(method, seed), f"{prefix}-{seed}"
                rel = f"training/{arm}"
                posix = f"{rel}/{stem}.pt"
                resource_rel = f"{rel}/{('resources_2000' if b=='B1' else stem)}.json"
                needed.update({posix, resource_rel, f"{rel}/updates.jsonl", f"{rel}/done.json", f"{rel}/step_0.pt"})
                r = read(P82 / resource_rel)
                u = r["totals"]
                assert r["step"] == 2000 if b == "B1" else (u["tokens"] == 2_000_000 if b == "B2" else 60 <= u["gpu_event_s"] < 60.1)
                cases[b][name] = dict(arm=arm, sha256=hashes[posix],path=str(P82/posix),resource=str(P82/resource_rel),
                    step=r["step"],n=20000,training_seed=seed,method=method,card=6 if seed==822 else 0,
                    temperature=.9,gpu_event_s=u["gpu_event_s"],tokens=u["tokens"],auxiliary_tokens=u["auxiliary_tokens"],
                    exposures=u["exposures"],step_wall_s=u["step_wall_s"],snapshot_wall_s=r.get("snapshot_wall_s"),
                    peak_allocated=r["peak_allocated"],loss_main=r.get("generation"),loss_auxiliary=r.get("auxiliary"))
    for lock in ("evaluation_source","benchmark_source","data_freeze","analysis_source"):
        p = P82 / "manifests" / f"{lock}.sha256"
        needed.add(str(p.relative_to(P82)))
        needed.update(line.split("  ",1)[1] for line in p.read_text().splitlines())
    for p in (P82/"manifests").glob("*requests.json"):
        needed.add(str(p.relative_to(P82)))
    def verify(name):
        value = sha(P82/name)
        if value != hashes[name]:
            raise ValueError(f"Frozen SHA mismatch: {name}")
        return name,value
    with ThreadPoolExecutor(max_workers=8) as pool:
        verified = dict(pool.map(verify,sorted(needed)))
    assert sha(START) == START_SHA
    assert len(STOI) == 183
    for b, models in cases.items():
        for seed in SEEDS:
            for method in ("MLE","K2"):
                c = models[case_name(method, seed)]
                raw = [json.loads(line) for line in (P82/"training"/c["arm"]/"updates.jsonl").read_text().splitlines()]
                assert len(raw) == 2000
                row = raw[c["step"]-1]
                assert row["step"]==c["step"] and row["totals"]["tokens"]==c["tokens"]
                assert row["totals"]["auxiliary_tokens"]==c["auxiliary_tokens"]
                if b=="B3":
                    assert raw[c["step"]-2]["totals"]["gpu_event_s"]<60<=row["totals"]["gpu_event_s"]
            if b in ("B1","B2"):
                m,k = (models[case_name(t,seed)] for t in ("MLE","K2"))
                assert (m["step"],m["tokens"],m["exposures"])==(k["step"],k["tokens"],k["exposures"])
    common = ("P81_supervised_data_manifest.csv", "common_reference.json", "composition_ridge_identity.json")
    for name in common:
        assert sha(P81/"manifests"/name)==verified[f"manifests/{name}"]
        shutil.copyfile(P82/"manifests"/name, OUT/"manifests"/name)
    dump(OUT/"manifests/checkpoints.json",cases)
    dump(OUT/"manifests/identity_audit.json",dict(files=verified,initialization=dict(path=str(START),sha256=START_SHA),
        tokenizer=STOI,p82_seal_sha256=sha(seal),span=415,updates_seed_verified=True,all_budget_positions_verified=True))
    make_panel("benchmark",cases["B1"],40,used())

def used():
    out = set(occupied_seed_values())
    for p in sorted((P82/"manifests").glob("*requests.json")):
        out.update(q["rng"] for q in read(p))
    for i in (0,6):
        out.add(read(P82/"manifests"/f"benchmark_{i}.json")["benchmark_rng"])
    return out

def make_panel(phase, models, n, occupied):
    p = OUT/"manifests"/f"{phase}_requests.json"
    c = OUT/phase/"configs/cases.json"
    groups = sorted(read(P79/"manifests/validation_rows.json"), key=lambda r:uid(phase,"system",r["group"]))
    rows = []
    for batch in range(n//20):
        nonce=0
        rng=uid(phase,"batch",batch,nonce)%2**32
        while rng in occupied:
            nonce+=1
            rng=uid(phase,"batch",batch,nonce)%2**32
        occupied.add(rng)
        for j in range(20):
            i=batch*20+j
            g=groups[4*batch+j//5]
            rows.append(dict(candidate_id=i,request_id=f"P83-{phase}-{i:04d}",batch_id=batch,rng=rng,
                target_system=g["system"],validation_prompt_source=g["group"],crystal_group=f"P83-{phase}-{batch:02d}",
                condition={"formation_energy_per_atom":-1.}))
    dump(p,rows)
    dump(c,models)
    dump(c.with_name("execution_lock.json"),dict(requests_per_case=n,roster_sha256=sha(p),cases_sha256=sha(c)))
    (OUT/phase/"reconstruction").mkdir(exist_ok=True)

def plan():
    a,b = (read(OUT/"manifests"/f"benchmark_{card}.json") for card in (0,6))
    if a["token_sha256"] != b["token_sha256"]:
        raise ValueError("Benchmark differed across devices")
    per_batch = max(4.2,1.65*max(a["max_batch_s"],b["max_batch_s"]))
    card_cost = lambda n, count: math.ceil(75+count*(n/20*per_batch+36))
    spent = sum(x["wall_s"] for x in read(OUT/"logs/gpu_budget.json"))
    for n, phases in ((300,PHASES),(200,PHASES),(200,("B1","B3"))):
        caps=dict(zip(("0","6"),[card_cost(n,4),card_cost(n,2)],strict=True))
        forecast = spent + len(phases)*sum(caps.values())
        if forecast <= AUTH["max_gpu_seconds"]-90:
            break
    else:
        raise TimeoutError("Budget cannot support at least B1 and B3 at n=200")
    roster_occ=used()
    before=len(roster_occ)
    roster_occ.update(r["rng"] for r in roster("benchmark"))
    cases=read(OUT/"manifests/checkpoints.json")
    for phase in PHASES:
        make_panel(phase,cases[phase],n,roster_occ)
    dump(OUT/"configs/compute_lock.json",dict(n=n,phases=phases,not_run=[p for p in PHASES if p not in phases],
        launch_caps_s=caps,benchmark_gpu_s=spent,upper_forecast_gpu_s=forecast,max_gpu_s=AUTH["max_gpu_seconds"],
        per_batch_reserved_s=per_batch,previous_rng_count=before,formal_rng_count=len(roster_occ)-before-2))
    files=[OUT/"reports/P83_protocol.md",OUT/"configs/authorization.json",OUT/"configs/compute_lock.json",
           *sorted((OUT/"manifests").glob("*requests.json")),*sorted((OUT/"manifests").glob("benchmark_*.json")),
           *(OUT/b/"configs"/f for b in PHASES for f in ("cases.json","execution_lock.json"))]
    (OUT/"manifests/formal_freeze.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in files))
    print(n,phases,forecast,flush=True)

if __name__=="__main__":
    import sys
    {"prepare":prepare,"plan":plan}[sys.argv[1]]()
