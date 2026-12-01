"""Seal historical identities and new paired rosters before outcome access."""
import hashlib
import sys
from common101 import *


def seed_records(obj, previous):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"rng", "rng_seed", "sampling_seed"} and isinstance(v, int):
                previous.add(v)
            elif isinstance(v, (list, dict)):
                seed_records(v, previous)
    elif isinstance(obj, list):
        for row in obj:
            seed_records(row, previous)


def main():
    from data45 import STOI
    import model, sample30, mask30, generate86, reference100, models92, kv, data45, readout28
    import guarded_cpu96, reconstruction_backend
    checks = {n: index(n) for n in (81, 93, 96, 97, 100)}
    locked = set()
    def auth(n, f):
        return authenticate(n, f, checks, locked)
    assert read(auth(100, "manifests/vocabulary.json")) == STOI and len(STOI) == 183
    selection = read(auth(100, "manifests/heldout_lock.json"))
    p100 = read(auth(100, "manifests/cases.json"))
    for n, f in [(96, "manifests/P96_final_verification.json"), (81, "manifests/common_reference.json"),
                 (81, "manifests/D20000_training_lock.json"), (97, "manifests/sampling_contract.json"),
                 (100, "manifests/analysis_config.json"), (100, "src/reference100.py"),
                 (100, "reports/P100_final_decision.md"), (96, "src/reconstruction_backend.py"),
                 (96, "src/guarded_cpu96.py"), (96, "manifests/P96_evaluation_assets_sha256.csv")]:
        auth(n, f)
    for m in (model, sample30, mask30, generate86, reference100, models92, kv, data45, readout28,
              guarded_cpu96, reconstruction_backend):
        locked.add(Path(m.__file__).resolve())
    cases, roster, request_rows, scanned = {}, {}, [], []
    previous = set()
    for n in range(92, 101):
        directories = list(EXP.glob(f"P{n}_*"))
        for d in directories:
            files = set(p for area in (d/"manifests", *d.glob("runs/*/manifests")) if area.is_dir()
                        for p in area.glob("*.json") if "request" in p.name or "roster" in p.name)
            for p in sorted(files):
                seed_records(read(p), previous)
                scanned.append(p)
    historic_seed_count = len(previous)
    for seed in SEEDS:
        original = read(auth(93, f"runs/{seed}/test/configs/cases.json"))
        owners = auth(93, f"runs/{seed}/manifests/test_owners.json")
        auth(93, f"runs/{seed}/manifests/input_identity.json")
        original_rows = read(auth(93, f"runs/{seed}/manifests/test_requests.json"))
        assert original_rows and all(q["condition"] == {"formation_energy_per_atom": TARGET} for q in original_rows)
        arm_order = sorted(ARMS, key=lambda arm: (arm != "K2", arm))
        train_orders = set()
        for arm in arm_order:
            method = "K2" if arm == "K2" else "PRA"
            base = original[f"{method}-u2000"]
            evidence = next(q for q in p100 if q["seed"] == seed and q["arm"] == method)
            assert base["path"] == evidence["path"] and sha(base["path"]) == base["sha256"] == evidence["sha256"]
            assert base["step"] == 2000 and base["n"] == 20000 and base["temperature"] == .9
            case = dict(base, arm=arm, card=6 if seed == 9302 or (seed == 9303 and arm in ("K2","PRA")) else 0,
                        tokenizer_sha256=sha(P[100]/"manifests/vocabulary.json"),
                        official_owners_sha256=sha(owners), head_path=None, head_sha256=None, added_parameters=0)
            locked.add(Path(base["path"]))
            if arm not in ("PRA","K2"):
                p = auth(100, f"data/head_{seed}_{arm}.pt")
                meta = read(auth(100, f"data/head_{seed}_{arm}.json"))
                assert meta["checkpoint_sha256"] == sha(p) == selection["models"][key(seed,arm)]["checkpoint_sha256"]
                assert meta["base_checkpoint_sha256"] == base["sha256"] and meta["steps"] == 320
                train_orders.add(meta["train_order_sha256"])
                case.update(head_path=str(p), head_sha256=sha(p), added_parameters=meta["additional"],
                            training_steps=meta["steps"], trained_parameters=meta["parameters"])
            cases[key(seed,arm)] = case
        assert len(train_orders) == 1
        roster[str(seed)] = {}
        for phase, n in (("smoke",20),("formal",N)):
            rs = []
            offset = uid("P101-crystal-systems-v1",seed,phase)%len(original_rows)
            for b in range(n//BATCH):
                nonce = 0
                while (rng := uid("P101-paired-v1",seed,phase,b,nonce)%2**32) in previous:
                    nonce += 1
                previous.add(rng)
                for j in range(BATCH):
                    i=b*BATCH+j
                    system=original_rows[(i+offset)%len(original_rows)]["target_system"]
                    rs.append(dict(request_id=f"P101:{phase}:{seed}:{i:04d}",candidate_id=i,batch_id=b,rng=rng,
                                   target_system=system,crystal_group=f"P101:{phase}:{seed}:{b:02d}",
                                   condition={"formation_energy_per_atom":TARGET}))
            roster[str(seed)][phase] = rs
            if phase == "formal":
                for arm in ARMS:
                    c = cases[key(seed,arm)]
                    request_rows.extend(r | dict(arm=arm,training_seed=seed,checkpoint_sha256=c["sha256"],
                        pointer_sha256=c["head_sha256"],temperature=.9,top_k=50,top_p=.9,max_tokens=415,
                        parser_sha256=sha(Path(readout28.__file__)),c2_sha256=sha(Path(mask30.__file__)),
                        p96_sha256=sha(Path(reconstruction_backend.__file__)),
                        common_bank_sha256=sha(P[81]/"manifests/common_reference.json")) for r in rs)
    assert len(request_rows) == 15*N and len({(r["request_id"],r["arm"]) for r in request_rows}) == 15*N
    emit(M/"P101_request_manifest.csv",request_rows)
    emit(M/"P101_model_arm_manifest.csv",cases.values())
    emit(M/"P101_checkpoint_manifest.csv",({k:v for k,v in c.items() if k in
        ("training_seed","arm","path","sha256","head_path","head_sha256","tokenizer_sha256","step","official_owners_sha256")} for c in cases.values()))
    dump(M/"cases.json",cases)
    dump(M/"rosters.json",roster)
    dump(M/"sampling_admission.json",dict(historical_rng_unique=historic_seed_count,history_files=[str(p) for p in scanned],
         formal_request_sets=len(request_rows),shared_batch=BATCH,n=N,smoke_excluded=True,cpu_imports="PASS"))
    dump(M/"authorization.json",dict(host="compute-2",cards=CARDS,share=True,total_gpu_s=7200,
         smoke_worker_cap_s=175,formal_worker_cap_s=3350,
         user_sha256=sha(M/"user_protocol.md")))
    seal(M/"historical.sha256",locked)
    seal(M/"formal.sha256",[M/f for f in ("user_protocol.md","authorization.json","cases.json","rosters.json",
        "P101_request_manifest.csv","P101_model_arm_manifest.csv","P101_checkpoint_manifest.csv","sampling_admission.json")]+
        [R/"P101_protocol.md",M/"historical.sha256"])
    print("CHECKPOINTS AND 7500 REQUESTS SEALED",len(locked),len(scanned),flush=True)


if __name__ == "__main__":
    main()
