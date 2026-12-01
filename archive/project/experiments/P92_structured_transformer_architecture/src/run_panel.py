"""Bind sealed P88/P86 kernels to an independent P89/P92 seed directory."""
from pathlib import Path
import argparse
import os
import re
import shutil
import sys

import common88 as legacy
from core86 import dump, read, sha

TOP = Path(__file__).resolve().parents[1]
TRACK = TOP.name[:3]
EXP = TOP.parent
P88 = EXP / "P88_adamtp_structure_aware_mechanism"
ARMS89 = ("MLE", "K2", "AdaMTP", "TypeMatchedRandom", "FixedCoverage")
STEPS = (0, 250, 500, 1000, 1500, 2000)
CARDS = {"0": "GPU-REDACTED", "6": "GPU-REDACTED"}
SEEDS = {"P89": (8901, 8902, 8903), "P92": (9201,)}
OLD_CONFIG = legacy.CFG.copy()
P88_UID = legacy.uid


def uid(seed, *parts):
    return P88_UID(seed, *parts) if TRACK == "P89" else P88_UID("P92-20261128", seed, *parts)


def history_seeds():
    from panels82 import occupied_seed_values
    files, seeds, occupied, errors = set(), set(), set(occupied_seed_values()), []
    for stage in sorted(EXP.glob("P*")):
        match = re.match(r"P(\d+)", stage.name)
        if not match or not 14 <= int(match[1]) <= (88 if TRACK == "P89" else 91):
            continue
        for base in (stage, *sorted((stage / "runs").glob("[0-9]*"))):
            for directory, patterns in (("manifests", ("*requests.json", "*lock.json", "*identity.json", "*seed*.json")),
                                        ("configs", ("*.json",)), ("config", ("*.json",))):
                for pattern in patterns:
                    files.update((base / directory).glob(pattern))

    def scan(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("seed", "seeds", "train_seed", "train_seeds", "training_seed", "training_seeds", "optimization_seed"):
                    for member in (value if isinstance(value, list) else [value]):
                        if type(member) is int:
                            seeds.add(member)
                elif key == "rng" and type(value) is int:
                    occupied.add(value)
                if isinstance(value, (list, dict)):
                    scan(value)
        elif isinstance(node, list):
            for value in node:
                if isinstance(value, (list, dict)):
                    scan(value)

    for f in sorted(files):
        try:
            scan(read(f))
        except (OSError, ValueError) as error:
            errors.append([str(f), repr(error)])
    if TRACK == "P92":
        other = EXP / "P89_fixedcoverage_multiseed_validation" / "runs"
        for fname in other.glob("[0-9]*/manifests/*_source_requests.json"):
            occupied.update(x["rng"] for x in read(fname))
        seeds.update(SEEDS["P89"])
    assert not set(SEEDS[TRACK]) & seeds, sorted(set(SEEDS[TRACK]) & seeds)
    dump(TOP / "manifests/seed_audit.json", dict(checked=[str(f.relative_to(EXP)) for f in sorted(files)],
        observed_train_seeds=sorted(seeds), errors=errors, old_rngs=len(occupied), new_train_seeds=SEEDS[TRACK]))
    return occupied


def upstream():
    entries = {}
    for stage, names in {
        P88: ("src/train88.py", "src/masks88.py", "src/events88.py", "src/plans88.py", "src/common88.py", "src/worker88.py",
              "manifests/P88_token_role_manifest.parquet", "manifests/P88_structural_event_manifest.parquet",
              "manifests/P88_event_arrays.npz", "manifests/P88_fixed_coverage_quotas.json", "training/FixedCoverage/step_1500.pt",
              "manifests/adam_depths.npy", "manifests/adam_entropy.json", "configs/protocol.json", "reports/P88_final_decision.md"),
        legacy.P86: ("src/core86.py", "src/architecture86.py", "src/generate86.py", "src/stats86.py",
                     "src/panels86.py", "src/validation86.py", "manifests/input_identity.json"),
        EXP / "P91_moe_attention_architecture_research": ("reports/P91_final_decision.md",),
        EXP / "P90_beyond_mtp_transformer_component_search": ("reports/P90_final_decision.md",),
    }.items():
        sums = dict(line.split("  ", 1)[::-1] for line in (stage / "SHA256SUMS").read_text().splitlines())
        for name in names:
            f = stage / name
            assert sha(f) == sums[name], f
            entries[str(f)] = sums[name]
    dump(TOP / "manifests/upstream_sha.json", entries)
    return entries


def freeze(seed, occupied, arms, entries):
    import core82
    from data45 import START, START_SHA, STOI
    meta = read(P88 / "manifests/input_identity.json")
    val = Path(meta["validation_path"])
    assert sha(START) == START_SHA == meta["start_sha256"] and STOI == meta["vocab"] and len(STOI) == 183
    assert sha(core82.P81 / "manifests/D20000_rows.json") == meta["D20000_sha256"]
    assert sha(val) == meta["validation_sha256"]
    pool = sorted(read(val), key=lambda r: uid(seed, "heldout-conditions", r["group"]))
    assert set(r["group"] for r in pool).isdisjoint(r["group"] for r in core82.rows(20000))
    run = TOP / "runs" / str(seed)
    manifests = run / "manifests"
    manifests.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    (run / "runtime").mkdir()
    core82.OUT = run
    core82.balance(20000, seed)
    _, tape = core82.tape(20000, seed)
    cfg = OLD_CONFIG | dict(seed=seed, arms=arms, target=-1., dev_n=200, formal_n=500 if TRACK == "P89" else 300,
       c0_n=100, boot_seed=seed * 100 + 41, boot_reps=4000, joint_save_steps=[0, 200, 250, 450, 500, 950, 1000, 1450, 1500],
       authorization=dict(host="compute-2", cards=CARDS, max_gpu_seconds=28800, shared=True, source=str(TOP / "manifests/user_protocol.md")),
       train_cards=dict(zip(arms, ([0, 0, 6, 0, 6] if TRACK == "P89" else [0, 6, 0, 6, 0])[:len(arms)], strict=True)))
    dump(run / "configs/protocol.json", cfg)
    dump(run / "configs/compute_lock.json", dict(arms=arms, tape_sha256=tape["tape_sha256"], max_updates=2000))
    dump(manifests / "input_identity.json", meta | dict(train_seed=seed, tape_sha256=tape["tape_sha256"]))
    for name in ("common_reference.json", "composition_ridge_identity.json", "P81_supervised_data_manifest.csv", "P81_nested_splits.json",
                 "adam_depths.npy", "adam_entropy.json", "P88_event_arrays.npz", "P88_fixed_coverage_quotas.json",
                 "P88_token_role_manifest.parquet", "P88_structural_event_manifest.parquet"):
        source = P88 / "manifests" / name
        if name in ("P88_token_role_manifest.parquet", "P88_structural_event_manifest.parquet"):
            dump(manifests / f"{name}.identity.json", dict(path=str(source), sha256=entries[str(source)]))
        else:
            shutil.copyfile(source, manifests / name)
    assert sha(manifests / "adam_depths.npy") == read(manifests / "adam_entropy.json")["depth_sha256"]
    offset = 0
    for phase, count in (("dev", cfg["dev_n"]), ("test", cfg["formal_n"])):
        panel = []
        prefix = f"{TRACK}-{seed}-{phase}"
        assert offset + count // 5 <= len(pool)
        for batch_id in range(count // 20):
            attempt = 0
            while (rng := uid(seed, phase, batch_id, attempt) % 2**32) in occupied:
                attempt += 1
            occupied.add(rng)
            for slot in range(20):
                k = 20 * batch_id + slot
                cond = pool[offset + k // 5]
                panel.append(dict(candidate_id=k, request_id=f"{prefix}-{k:04d}", batch_id=batch_id, rng=rng,
                    target_system=cond["system"], validation_prompt_source=cond["group"],
                    crystal_group=f"{prefix}-{batch_id:03d}", condition=dict(formation_energy_per_atom=-1.0)))
        offset += count // 5
        dump(manifests / f"{phase}_source_requests.json", panel)
    dump(manifests / "upstream_sha.json", entries)
    files = [run / "configs/protocol.json", TOP / "manifests/user_protocol.md"]
    legacy.freeze(manifests / "protocol.sha256", files, parent=TOP.parent if False else Path("/"))
    legacy.freeze(manifests / "data_freeze.sha256", [*manifests.glob("D20000*"), *manifests.glob("*source_requests.json"),
        manifests / "input_identity.json", manifests / "P88_event_arrays.npz", manifests / "P88_fixed_coverage_quotas.json",
        manifests / "adam_depths.npy", manifests / "common_reference.json", manifests / "composition_ridge_identity.json",
        run / "configs/compute_lock.json"], parent=Path("/"))
    lock_absolute(manifests / "protocol.sha256")
    lock_absolute(manifests / "data_freeze.sha256")
    source_names = ("train88.py", "masks88.py", "plans88.py", "events88.py")
    sources = [Path(__file__), TOP / "src/dispatch.py", TOP / "src/env_new.sh", *(P88 / "src" / f for f in source_names)]
    if TRACK == "P92":
        sources += [TOP / "src/models92.py", TOP / "src/train92.py", TOP / "src/check92.py"]
    write_absolute(manifests / "training_source.sha256", sources)
    print(f"{TRACK} {seed}: data/requests confirmed, {tape['tape_sha256']}", flush=True)


def write_absolute(output, files):
    output.write_text("".join(f"{sha(f)}  {f}\n" for f in files))


def lock_absolute(f):
    f.write_text("".join(f"{checksum}  /{name}\n"
                         for checksum, name in (l.split("  ", 1) for l in f.read_text().splitlines())))


def bind(seed):
    assert seed in SEEDS[TRACK]
    run = TOP / "runs" / str(seed)
    cfg = read(run / "configs/protocol.json")
    legacy.ROOT, legacy.CFG, legacy.SEED, legacy.CARDS = run, cfg, seed, cfg["train_cards"]
    legacy.ARMS = (*ARMS89[:3], "RandomMatched", *ARMS89[3:], "StructureAware")
    legacy.AUTH = cfg["authorization"]
    legacy.verify.__defaults__ = (run,)
    legacy.freeze.__defaults__ = (run,)
    import core82
    core82.OUT = run
    legacy.bind_core()
    return run, cfg


def make_panel(run, cfg, phase):
    from panels86 import baseline, checked, write
    if checked(phase):
        return
    d = run / "manifests"
    arms = cfg["arms"]
    def candidate(arm, physical):
        if not physical:
            return baseline()
        home = run / "training" / arm
        done = read(home / "done.json")
        assert done["total_updates"] == 2000
        joint = physical - done["warm_steps"]
        state = read(home / f"step_{joint}.json")
        assert state["physical_updates"] == physical
        p = home / f"step_{joint}.pt"
        t = state["totals"]
        return dict(method=arm, path=str(p), sha256=sha(p), step=joint, physical_updates=physical, n=20000, training_seed=cfg["seed"],
                    temperature=cfg["temperature"], tokens=t["tokens"], auxiliary_tokens=t["auxiliary_tokens"],
                    gpu_event_s=t["gpu_event_s"], exposures=t["exposures"], validation=state["validation"])
    if phase == "dev":
        cases = {"F0":baseline()}
        for arm in arms:
            cases.update({f"{arm}-u{s:04d}": candidate(arm, s) for s in STEPS[1:]})
        row = read(d / "dev_source_requests.json")
        extras = ()
    else:
        owners = d / "test_owners.json"
        selection = d / "selection.json"
        if phase == "test":
            from core86 import manifest
            scores = read(run / "dev/analysis/metrics.json")
            dev = manifest("dev")
            cases = {"F0":baseline(), "FT":baseline(1.08)}
            picks = {"Frozen": "F0", "FrozenT1.08": "FT"}
            matched, choices = {}, {}
            cutoff = scores["F0"]["metrics"]["ALIGNN"]["novel"] - 5
            for arm in arms:
                options = []
                for k in ("F0", *(f"{arm}-u{s:04d}" for s in STEPS[1:])):
                    metric = scores[k]["metrics"]["ALIGNN"]
                    options.append(dict(case=k, physical=dev[k].get("physical_updates", 0), joint=metric["joint"],
                                        novel=metric["novel"], allowed=metric["novel"] >= cutoff - 1.e-9))
                best = max(x["joint"] for x in options if x["allowed"])
                choice = min((x for x in options if x["allowed"] and best-x["joint"] < 1.-1.e-9), key=lambda x: x["physical"])
                picks[arm] = key = choice["case"]
                cases[key] = dev[key]
                choices[arm] = dict(choice=choice, options=options, selected_sha256=cases[key]["sha256"])
                if TRACK == "P89":
                    final = f"{arm}-u2000"
                    cases[final] = dev[final]
                    matched[arm] = final
            dump(owners, dict(selected=picks, full2000=matched))
            dump(selection, dict(choices=choices, cutoff=cutoff, development_sha256=sha(run / "dev/analysis/metrics.json")))
            extras = (owners, selection)
            row = read(d / "test_source_requests.json")
        else:
            from core86 import manifest
            prior = manifest("test")
            scope = read(owners)["selected"]
            cases = {key: prior[key] for key in dict.fromkeys(scope.values())}
            row = read(d / "test_source_requests.json")[:cfg["c0_n"]]
            extras = ()
    for i, key in enumerate(cases):
        cases[key] = cases[key] | {"card": (i % 2) * 6}
    write(phase, cases, row, extras)


def child(seed, action, target):
    run, cfg = bind(seed)
    if action == "train":
        assert target in cfg["arms"]
        if TRACK == "P92" and target not in ("MLE", "K2"):
            from train92 import run as training
        else:
            from train88 import run as training
        training(target)
    elif action == "plans":
        assert TRACK == "P89"
        import plans88
        plans88.lock_reference()
        for arm in ("TypeMatchedRandom", "FixedCoverage"):
            plans88.make(arm)
    elif action == "panel":
        make_panel(run, cfg, target)
    elif action == "probe":
        import check92
        import torch
        torch.set_num_threads(1)
        models = tuple(x for x in cfg["arms"] if x not in ("MLE","K2"))
        for arm in models:
            result = check92.check(arm,"cuda")
            dump(TOP / "manifests" / f"cuda_{arm}.json",result)
    elif action == "generate":
        import worker88
        if TRACK == "P92":
            from models92 import install_generation
            install_generation(seed)
            # P88's worker would wrap every new architecture as an AdaMTP variant.
            import generate86
            generate86.run(target)
        else:
            sys.argv = [sys.argv[0], action, target]
            worker88.main()
    elif action in ("reconstruction", "alignn", "statistics"):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        import core86
        phase = run / target
        cases = tuple(core86.manifest(target))
        if action == "reconstruction":
            import reconx
            reconx.OUT, reconx.CASES = phase, cases
            cpus = reconx.choose_cpus
            reconx.choose_cpus = lambda offset, count: cpus(offset, int(os.environ.get("P_RECON_CPUS", "52")))
            sys.argv = [sys.argv[0], "formal"]
            reconx.main()
        elif action == "alignn":
            import score77
            score77.OUT = phase
            score77.cases = lambda _: cases
            score77.main(int(TRACK[1:]))
        else:
            from concurrent.futures import ProcessPoolExecutor
            import stats86
            stats86.old.ProcessPoolExecutor = lambda max_workers: ProcessPoolExecutor(max_workers=min(max_workers, 10))
            stats86.run(target)
    else:
        raise ValueError(action)


def main():
    if sys.argv[1] == "prepare":
        args = tuple(sys.argv[2:]) or ARMS89
        entries = upstream()
        occupied = history_seeds()
        for seed in SEEDS[TRACK]:
            freeze(seed, occupied, args, entries)
    else:
        _, seed, action, target = sys.argv
        child(int(seed), action, target)


if __name__ == "__main__":
    main()
