"""Evaluate each P29 request at the first EOS and retain all failures."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
import os
from pathlib import Path
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io29 import DATA, HERE, MODES, P26, PLAN, SEED, csv_out, dump, read, rows
from mbr28 import fingerprint, similarity
from reaudit28 import stats, unavailable
from readout28 import decode_completion
from structure_eval import calculate, init, mkdir_output

A_ARMS = ("A0", "A1", "A2", "A3")
G_ARMS = ("G0", "G2_g0", "G2_g0.5", "G1", "G2_g1.5", "G2_g2")
STAGES = {"serialization": A_ARMS, "cfg": G_ARMS}
PAIRS = {
    "serialization": (("A1", "A0"), ("A2", "A0"), ("A2", "A1"), ("A3", "A2")),
    "cfg": tuple((a, b) for a in G_ARMS if a not in ("G0", "G1") for b in ("G0", "G1"))
    + (("G1", "G0"),),
}
BOOTSTRAP_SEED = 2026112905
BOOTSTRAP_REPEATS = 20000
N_PER_ARM = PLAN["generation_blocks"] * PLAN["generation_batch"]


def hit(r):
    pred = r.get("eform_proxy")
    return bool(r["reasonable"] and pred is not None and math.isfinite(pred)
                and abs(pred - PLAN["target"]) <= PLAN["half_width"])


def references(frame):
    admitted = {r["group"] for r in read(DATA / "train_views.json")}
    comp = {r["composition"] for r in frame if r["reasonable"]}
    ref = defaultdict(list)
    for r in rows(P26 / "reports/P26_dataset_A_manifest.csv"):
        if r["Split"] == "train" and r["Group_ID"] in admitted and r["Composition"] in comp:
            ref[r["Composition"]].append(Structure.from_str(r["CIF"], fmt="cif"))
    return ref


def summarize(frame, evidence, meter):
    out = stats(frame)
    assert out["hits"] == sum(map(hit, frame))
    n = out["n"]
    valid = out["reasonable"]
    accepted = out["unique_ids"]
    novel_id = [i for i in accepted if evidence[i]["novel_to_train"]]
    fingerprints = [evidence[i]["fingerprint"] for i in accepted]
    distances = [1. - similarity(a, b) for a, b in combinations(fingerprints, 2)]
    successful = [r for r in frame if r["reasonable"]]
    gpu = sum(float(t["seconds"]) for t in meter)
    end = gpu + out["service_seconds"]
    lengths = [r["first_eos"] for r in frame if r["first_eos"] is not None]
    return dict(out, rate_reasonable=valid / n if n else None,
                rate_hit_all=out["hits"] / n if n else None,
                rate_hit_reasonable=out["hits"] / valid if valid else None,
                rate_hit_proxy=out["hits"] / out["proxy_n"] if out["proxy_n"] else None,
                novel_unique=len(novel_id), novel_unique_ids=novel_id,
                unique_compositions=len({r["composition"] for r in successful}),
                compositions=dict(Counter(r["composition"] for r in successful)),
                crystal_systems=dict(Counter(evidence[r["sample_id"]]["crystal_system"] for r in successful)),
                composition_diversity=out["diversity"],
                structural_diversity=float(np.mean(distances)) if distances else None,
                mean_first_eos=float(np.mean(lengths)) if lengths else None,
                no_eos=sum(r["first_eos"] is None for r in frame),
                mean_returned_tokens=float(np.mean([len(r["token_ids"]) for r in frame])) if n else None,
                gpu_sample_seconds=gpu, cpu_stage_seconds={
                    k: sum(r.get("stage_wall", {}).get(k, 0) for r in frame)
                    for k in ("syntax_s", "parse_s", "graph_s", "reconstruct_s")},
                physical_fw=sum(int(t["physical_fw"]) for t in meter),
                logical_branch_rows=sum(int(t["logical_branch_rows"]) for t in meter),
                unique_per_gpu_min=60 * out["unique"] / gpu if gpu else None,
                unique_per_service_min=60 * out["unique"] / end if end else None,
                hits_per_service_min=60 * out["hits"] / end if end else None)


def paired(a, b, report, idx):
    """Resample shared request indices inside each original sampling block."""
    assert len(a) == len(b) == N_PER_ARM
    assert [(r["candidate_id"], r["rng_seed"], r["target_system"]) for r in a] == [
        (r["candidate_id"], r["rng_seed"], r["target_system"]) for r in b]
    rs = np.random.default_rng(BOOTSTRAP_SEED)
    blocks = [np.array([i for i, r in enumerate(a) if r["phase"] == j])
              for j in range(PLAN["generation_blocks"])]
    sampled = np.column_stack([rs.choice(q, (BOOTSTRAP_REPEATS, len(q))) for q in blocks])
    m, x, y = idx
    unique_x = set(report[f"{x}:{m}"]["unique_ids"])
    unique_y = set(report[f"{y}:{m}"]["unique_ids"])
    variables = {
        "reasonable": ([r["reasonable"] for r in a], [r["reasonable"] for r in b]),
        "hits": (list(map(hit, a)), list(map(hit, b))),
        "unique_representative": ([r["sample_id"] in unique_x for r in a],
                                  [r["sample_id"] in unique_y for r in b]),
    }
    outcomes = {}
    for name, (left, right) in variables.items():
        diff = np.asarray(left, dtype=int) - np.asarray(right, dtype=int)
        ci = np.quantile(100 * diff[sampled].mean(axis=1), (.025, .975)).tolist()
        outcomes[name] = dict(delta_count=int(diff.sum()), delta_pp=float(100 * diff.mean()),
                              ci_pp=ci, per_block=[int(diff[q].sum()) for q in blocks])
    return outcomes


def matched_time(a, b, predictions, meters, evidence):
    left, right = meters[a], meters[b]
    cap = min(sum(float(t["seconds"]) for t in tt) for tt in (left, right))
    result = {"common_gpu_seconds": cap}
    for key, ts in ((a, left), (b, right)):
        selected = []
        used = 0.
        for t in sorted(ts, key=lambda t: int(t["block"])):
            used += float(t["seconds"])
            if used > cap + 1e-8:
                break
            selected.append(t)
        ids = {int(t["block"]) for t in selected}
        sub = [r for r in predictions[key] if r["phase"] in ids]
        out = summarize(sub, evidence, selected)
        result[key[0]] = {v: out[v] for v in ("n", "unique", "hits", "reasonable", "gpu_sample_seconds")}
    return result


def evaluate(stage):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    start = time.monotonic()
    run = HERE / "runs" / str(SEED)
    raw = read(run / f"{stage}_raw_samples.json")
    timing = rows(run / f"{stage}_generation_timing.csv")
    assert len(raw) == len(STAGES[stage]) * len(MODES) * N_PER_ARM
    assert len({r["sample_id"] for r in raw}) == len(raw)
    output = run / "eval" / stage
    outputs = {(a, m): output / a / m for a in STAGES[stage] for m in MODES}
    for dest in outputs.values():
        mkdir_output(dest)
    todo = []
    done = []
    for item in raw:
        arm, mode = item["model_arm"], item["arm"]
        body, pos, status = decode_completion(item["token_ids"])
        assert (body or "", pos, status) == (item["slices"], item["first_eos"], item["readout_status"])
        assert item["condition"]["formation_energy_per_atom"] == PLAN["target"]
        p = outputs[arm, mode]
        r = dict(item, evidence_dir=str(p))
        if status != "OK":
            done.append(unavailable(r, status))
        else:
            todo.append((str(p), r))
    scratch = HERE / "runtime" / f"{stage}_scratch"
    scratch.mkdir()
    workers = min(24, len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(scratch,)) as pool:
        done.extend(pool.map(calculate, todo))
    assert len(done) == len(raw)
    train_ref = references(done)
    matcher = StructureMatcher(ltol=.2, stol=.3, angle_tol=5)
    evidence = {}
    for r in done:
        if not r["reasonable"]:
            continue
        st = Structure.from_dict(read(Path(r["evidence_dir"]) / r["structure_json"]))
        is_novel = not any(matcher.fit(st, s) and matcher.fit(s, st)
                           for s in train_ref[r["composition"]])
        system = st.get_space_group_info(symprec=.1)[1]
        r["novel_to_P29_train"] = is_novel
        r["realized_space_group"] = system
        limits = (2, 15, 74, 142, 167, 194, 230)
        from io29 import SYSTEMS
        evidence[r["sample_id"]] = dict(fingerprint=fingerprint(st), novel_to_train=is_novel,
                                       crystal_system=next(s for s, lim in zip(SYSTEMS, limits) if system <= lim))
    done = sorted(done, key=lambda r: (r["model_arm"], r["arm"], r["candidate_id"]))
    dump(output / "outcomes.json", done)
    frames, meters, aggregate = {}, {}, {}
    for a, mode in outputs:
        frame = [r for r in done if (r["model_arm"], r["arm"]) == (a, mode)]
        meter = [t for t in timing if (t["label"], t["decoder"]) == (a, mode)]
        assert len(frame) == N_PER_ARM and sum(int(t["requests"]) for t in meter) == N_PER_ARM
        frames[a, mode], meters[a, mode] = frame, meter
        aggregate[f"{a}:{mode}"] = summarize(frame, evidence, meter)
    pairs, clocks = {}, {}
    for a, b in PAIRS[stage]:
        for mode in MODES:
            key = f"{a}-{b}:{mode}"
            pairs[key] = paired(frames[a, mode], frames[b, mode], aggregate, (mode, a, b))
            clocks[key] = matched_time((a, mode), (b, mode), frames, meters, evidence)
    receipt = dict(stage=stage, requests=len(done), reconstruction_dispatched=len(todo), workers=workers,
                   cpu_wall_s=time.monotonic() - start, evaluation=aggregate, paired=pairs,
                   equal_inference_time_exploratory=clocks, bootstrap_seed=BOOTSTRAP_SEED,
                   bootstrap_repeats=BOOTSTRAP_REPEATS)
    dump(output / "aggregate.json", receipt)
    csv_out(output / "outcomes.csv", [{k:r.get(k) for k in (
        "sample_id", "model_arm", "arm", "candidate_id", "phase", "rng_seed", "checkpoint_sha",
        "first_eos", "readout_status", "status", "syntax_valid", "parse_ok", "native_graph_ok",
        "full_reconstruction", "reasonable", "composition", "structure_json", "eform_proxy",
        "novel_to_P29_train", "realized_space_group", "wall_s", "evidence_dir")} for r in done])
    print(stage, len(done), {k:(v["reasonable"], v["unique"], v["hits"])
                             for k,v in aggregate.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    evaluate(p.parse_args().stage)
