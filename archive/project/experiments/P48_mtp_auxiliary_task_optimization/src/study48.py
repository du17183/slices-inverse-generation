"""Experiment identities, admitted historical checkpoints and disjoint request groups."""
from hashlib import sha256
from pathlib import Path

from study47 import START, START_SHA, data, dump, get, sha

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
P46 = HERE.parent / "P46_mtp_k2_replication"
P47 = HERE.parent / "P47_constraint_aware_mtp"
P45 = HERE.parent / "P45_advanced_sequence_architecture"
P27 = HERE.parent / "P27_pretrain_transfer"
DATA = HERE / "data"
RUNS = HERE / "runs"
PLAN = data(HERE / "config/plan.json")
SCHEDULE = P46 / "data/schedule_42.npy"
HISTORY = {"W0": P46 / "runs/seed_42/M1", "W2": P47 / "runs/A3", "W4": P46 / "runs/seed_42/M3"}
WEIGHTS = {"W0": 0., "W1": .25, "W2": .5, "W3": .75, "W4": 1.}


def seed(*parts):
    msg = ":".join(map(str, (PLAN["sampling_seed_root"], *parts)))
    return int.from_bytes(sha256(msg.encode()).digest()[:8], "big")


def checkpoint(arm, step=None):
    if arm == "Frozen":
        return START, START_SHA, 0
    if arm == "GP_time":
        arm, step = "GP", data(RUNS / "GP/receipt.json")["matched_step"]
    step = step or PLAN["updates"]
    parent = HISTORY.get(arm, RUNS / arm)
    target = parent / f"step_{step}"
    path = target / "model.pt"
    if not path.exists() and arm in HISTORY:
        target = RUNS / f"{arm}_bridge" / f"step_{step}"
        path = target / "model.pt"
    return path, data(target / "identities.json")["model_sha"], step


def prepare():
    assert (DATA / "historical_audit.json").is_file()
    evidence = data(P27 / "data_manifest/data_lock.json")
    paths = {name: sha(ROOT / name) for name in evidence["p26_input_sha256"]}
    assert paths == evidence["p26_input_sha256"]
    for name in ("A_train.csv", "A_val.csv", "A_test.csv"):
        assert sha(P27 / "data_manifest" / name) == evidence["manifest_sha256"][name]
    for path in ("config/prereg.sha256", "config/execution.sha256"):
        import subprocess
        subprocess.run(["sha256sum", "--quiet", "-c", path], cwd=P47, check=True)
    manifest = data(P46 / "data/design_manifest.json")
    assert sha(SCHEDULE) == manifest["schedules"]["42"]["sha"]
    val = get("A_val")
    train = {row["group"] for row in get("A_train")}
    assert not train & {row["group"] for row in val}
    prior = [data(P45 / "data/roster.json"), data(P47 / "data/roster.json"), *data(P46 / "data/roster.json").values()]
    prior_groups = {row["crystal_group"] for rows in prior for row in rows}
    used_rng = {row["rng"] for rows in prior for row in rows}
    available = sorted((r for r in val if r["group"] not in prior_groups),
                       key=lambda r: (abs(r["energy"]-PLAN["target"]) > PLAN["proxy_window"], seed("group", r["group"])))
    groups = {}
    for name, count, offset in (("dev", PLAN["dev_count"], 0), ("pilot", PLAN["pilot_count"], PLAN["dev_count"]//10)):
        choice = available[offset:offset+count//10]
        assert len(choice) == count//10
        tape = [seed(name,"batch",j) % 2**32 for j in range(count//PLAN["gen_batch"])]
        assert len(tape) == len(set(tape)) and not set(tape) & used_rng
        used_rng.update(tape)
        records = []
        for row in choice:
            for repeat in range(10):
                i = len(records)
                k = i//PLAN["gen_batch"]
                records.append(dict(candidate_id=i, request_id=f"P48-{name}-{i:04d}", crystal_group=row["group"],
                    target_system=row["system"], repeat=repeat, batch_id=k, rng=tape[k],
                    condition={"formation_energy_per_atom": PLAN["target"]}))
        dump(DATA / f"requests_{name}.json", records)
        groups[name] = [r["group"] for r in choice]
    assert not set(groups["dev"]) & set(groups["pilot"])
    eligible = sorted((r["group"] for r in val if r["group"] not in groups["pilot"]), key=lambda g: seed("gradient", g))
    assert len(eligible) >= 144
    diagnostic = dict(batches=[eligible[i:i+4] for i in range(0,128,4)], one_step_targets=eligible[128:144])
    dump(DATA / "diagnostic_groups.json", diagnostic)
    for arm in HISTORY:
        p,d,_ = checkpoint(arm)
        assert sha(p)==d
    dump(DATA / "prepared.json", dict(status="PASS", holdout_groups=groups, historical_generation_groups=len(prior_groups),
         prior_rng_count=len({row["rng"] for rows in prior for row in rows}), training_schedule_sha=sha(SCHEDULE),
         start_sha=START_SHA, p26_sha=paths, history={a:str(HISTORY[a]) for a in HISTORY}))
    print("P48 request and reuse identities PASS", flush=True)


if __name__ == "__main__":
    prepare()
