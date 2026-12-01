"""P46 identity, fixed requests and equal-exposure schedules."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from data45 import START, START_SHA, get, data, sha, seed as seed45

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
P45 = HERE.parent / "P45_advanced_sequence_architecture"
DATA = HERE / "data"
PLAN = data(HERE / "config/plan.json")


def dump(path, value):
    tmp = path.with_suffix(".pending")
    with tmp.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def derived(*items):
    key = ":".join(map(str, (PLAN["tape_seed_label"], *items)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def seed_value(seed):
    return 45042 + (seed - 42) * 1009


def head_seed(seed):
    return 450423 + (seed - 42) * 1009


def schedule(train_count, seed):
    key = seed45("train-order") if seed == 42 else derived("train-order", seed)
    rng = np.random.default_rng(key)
    size = PLAN["updates"] * PLAN["batch"]
    order = np.concatenate([rng.permutation(train_count)
                            for _ in range((size + train_count - 1) // train_count)])
    return order[:size].astype(np.int32).reshape(PLAN["updates"], PLAN["batch"])


def roster():
    n = PLAN["gen_count"] // PLAN["requests_per_group"]
    val = get("A_val")
    def condition_priority(row):
        distance=abs(row["energy"]-PLAN["target"])
        within=distance<=PLAN["proxy_window"]
        return (not within,0. if within else distance,derived("conditions",row["group"]))
    val.sort(key=condition_priority)
    assert len(val) >= n
    out = {}
    used = set()
    for seed in PLAN["seeds"]:
        rows = []
        for ref in val[:n]:
            for j in range(PLAN["requests_per_group"]):
                i = len(rows)
                batch_id = i // PLAN["gen_batch"]
                rng = derived("sample", seed, batch_id) % (2**32)
                if i % PLAN["gen_batch"] == 0:
                    assert rng not in used
                    used.add(rng)
                rows.append(dict(candidate_id=i, request_id=f"P46-{seed}-{i:04d}", crystal_group=ref["group"],
                                 repeat=j, batch_id=batch_id, rng=rng, reference_energy=ref["energy"], condition={
                                     "formation_energy_per_atom":PLAN["target"]},target_system=ref["system"]))
        assert len(rows) == PLAN["gen_count"]
        out[str(seed)] = rows
    return out


def operations():
    rng = np.random.default_rng(PLAN["generation_policy_seed"])
    base = [(s, a) for s in PLAN["seeds"] for a in [*PLAN["arms"], PLAN["auxiliary_arm"]]]
    for i, (s,a) in enumerate([base[j] for j in rng.permutation(len(base))]):
        yield dict(seed=s,arm=a,first="C0" if i%2==0 else "C2",timing=None)
    for round_id in range(PLAN["timing_blocks"]):
        for i,a in enumerate(np.asarray(PLAN["arms"])[rng.permutation(4)].tolist()):
            yield dict(seed=42,arm=a,first="C0" if (round_id+i)%2==0 else "C2",timing=round_id+1)


def runpath(seed, arm, timing=None):
    if timing is None:
        return HERE/"runs"/f"seed_{seed}"/arm
    return HERE/"runs"/"timing"/f"round_{timing}"/arm
