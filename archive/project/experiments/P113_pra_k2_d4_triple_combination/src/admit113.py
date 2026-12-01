"""Admit historical files, checkpoint and only their frozen cohort addresses."""
from core113 import *


def main():
    protocol()
    checklist(P112, P112 / "manifests/prereg.sha256")
    verified = read(P112 / "manifests/delivery_verification.json")
    assert verified["status"] == "PASS" and verified["combination_status"] == {"PRA": "GO", "K2": "CONDITIONAL GO"}
    h = read(P112 / "manifests/combination_lock.json")
    check(P112 / "manifests/test_targets.json", h["rosters"]["test"])
    source = P97 / "manifests/checkpoint_admission.csv"
    check(source, h["historical_generator_source"])
    config = h["config"]
    for key, digest in [("vocabulary", config["service"]["vocabulary_sha256"]),
                        ("c2", config["service"]["c2_source_sha256"])]:
        check((P108 / config["files"][key]).resolve(), digest)
    assert config["service"]["precision"] == "float32" and config["service"]["scheduler"] == "B2"
    train = {}
    for seed in SEEDS:
        home = P93 / f"runs/{seed}"
        cfg = read(home / "configs/protocol.json")
        ids = read(home / "manifests/input_identity.json")
        check(Path(ids["start_checkpoint"]), ids["start_sha256"])
        check(Path(ids["validation_path"]), ids["validation_sha256"])
        check(home / f"manifests/D20000_seed{seed}_tape.npy", ids["tape_sha256"])
        train[seed] = dict(seed=seed, options=cfg["train_options"], identity={k: ids[k] for k in
                          ("start_sha256", "D20000_sha256", "validation_sha256", "tape_sha256")})
    assert len({str(r["options"]) for r in train.values()}) == 1
    for key in ("start_sha256", "D20000_sha256", "validation_sha256"):
        assert len({r["identity"][key] for r in train.values()}) == 1
    models = []
    for r in rows(source):
        if r["arm"] not in ARMS:
            continue
        path = Path(r["checkpoint"])
        check(path, r["sha256"])
        seed = int(r["seed"])
        totals = read(path.with_suffix(".json"))["totals"]
        assert seed in SEEDS and r["passed"] == "True" and int(r["step"]) == 2000
        models.append(dict(training_seed=seed, method=r["arm"], path=str(path), sha256=r["sha256"],
                           step=2000, **totals))
    for seed in SEEDS:
        group = [r for r in models if r["training_seed"] == seed]
        assert {r["method"] for r in group} == set(ARMS) and len(group) == 4
        assert len({r["tokens"] for r in group}) == 1
        assert {r["exposures"] for r in group} == {64000}
        assert all(r["auxiliary_tokens"] == (r["tokens"]-64000 if "K2" in r["method"] else 0) for r in group)
    for old in h["models"]:
        new = next(r for r in models if (r["method"], r["training_seed"]) ==
                   (old["method"], old["training_seed"]))
        assert all(new[k] == v for k,v in old.items())
    pilot = P111 / "manifests/validation_targets.json"
    check(pilot, read(P111 / "manifests/identity.json")["rosters"]["validation"]["sha256"])
    panels = {"test": read(P112 / "manifests/test_targets.json"), "pilot": read(pilot)[:32]}
    assert len(panels["test"]) == 104 and len(panels["pilot"]) == 32
    assert not ({r["material_id"] for r in panels["pilot"]} & {r["material_id"] for r in panels["test"]})
    for name, panel in panels.items():
        assert len({r["target_id"] for r in panel}) == len(panel)
        save(M / f"{name}_targets.json", panel)
    assets = [P112 / "README.md", P112 / "manifests/combination_lock.json", source,
              P93 / "src/combination.py", P93 / "src/train93.py",
              E / "P45_advanced_sequence_architecture/src/mtp45.py",
              E / "P45_advanced_sequence_architecture/src/data45.py",
              E / "P92_structured_transformer_architecture/src/models92.py",
              P112 / "src/scheduling112.py", P112 / "src/comb112.py",
              E / "P107_c2_aware_active_row_scheduling/src/request_state_manager.py",
              P108 / "inference/scheduler_interface.py", P111 / "src/b2_prompt.py",
              *[P111 / f"src/{f}111.py" for f in ("select","metrics","reconstruct","property")]]
    save(M / "experiment_lock.json", dict(status="PASS", models=models, training=train, config=config, K=8, R=3,
           rosters={s:sha(M/f"{s}_targets.json") for s in panels}, files={str(p):sha(p) for p in assets}, gpu_seconds=3600))
    emit(M / "checkpoint_audit.csv", models)


if __name__ == "__main__":
    main()
