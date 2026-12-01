"""Bind the read-only parents and prove that the current implementation passed CPU."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
P56=HERE.parent/"P56_innovation_discovery"
P46=HERE.parent/"P46_mtp_k2_replication"


def hash_file(path):
    h=sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    subprocess.run(["sha256sum","--check","--quiet","SHA256SUMS"], cwd=P56, check=True)
    subprocess.run(["sha256sum","--check","--quiet","manifests/analysis_lock.sha256"], cwd=HERE, check=True)
    sha_expected="ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e"
    base=ROOT/"experiments/P17_cross_attention/runs/eform/42/M1/model.pt"
    if hash_file(base)!=sha_expected:
        raise ValueError("Frozen MatterGPT checkpoint identity is wrong")
    old={l[66:].removeprefix("./"):l[:64] for l in (P46/"SHA256SUMS").read_text().splitlines() if len(l)>66}
    paths=[
        base, ROOT/"data/splits/split_manifest_v2.json",
        ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py",
        ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py",
        ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py",
        ROOT/"p15_20261122/src/constraints.py", ROOT/"p15_20261122/src/infer.py",
        ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
        ROOT/"experiments/P30_constrained_curriculum/src/sample30.py",
        ROOT/"experiments/P17_cross_attention/src/kv.py",
        ROOT/"experiments/P35_factorized_structured_head/src/heads35.py",
        ROOT/"experiments/P27_pretrain_transfer/src/model27.py",
        ROOT/"experiments/P27_pretrain_transfer/src/io27.py",
        P56/"SHA256SUMS", P56/"src/attachment.py", P56/"src/hybrid.py",
        P56/"reports/P56_hybrid_architecture_candidates.md", P56/"reports/P56_P57_execution_plan.md",
        HERE/"vendor/ssd_minimal.py", HERE/"configs/contract.json",
    ]
    for seed in (42,43,44):
        name=f"runs/seed_{seed}/M3/C2/raw.json"
        path=P46/name
        if hash_file(path)!=old[name]:
            raise ValueError(f"Frozen archive mismatch: {path}")
        paths.append(path)
    with (HERE/"manifests/frozen_inputs.json").open("w") as f:
        json.dump(dict(p56_files=100, checkpoint_sha256=sha_expected,
            tokenizer_sha256=hash_file(paths[1]),
            slices_commit=subprocess.check_output(["git","-C",str(ROOT/"repositories/SLICES-v4.0.2"),"rev-parse","HEAD"],text=True).strip(),
            upstream_ssm_commit="e9594ce1c732d97440f0332fdc43170a2294dbfa",
            frozen_paths={str(p):hash_file(p) for p in paths}),f,indent=2)
        f.write("\n")
    cpu=json.loads((HERE/"data/cpu_tests.json").read_text())
    assert cpu["status"]=="PASS" and cpu["tests"]["baseline_identity"]["scalar_zero_bitwise"]
    assert cpu["tests"]["branch_rollback_batch_eos"]["unrelated_condition_bitwise"]
    lock_files=sorted([*HERE.glob("src/*.py"), *HERE.glob("src/*.sh"), *HERE.glob("tests/*.py"),
        HERE/"benchmarks/run_gpu.py",HERE/"vendor/ssd_minimal.py", HERE/"configs/contract.json",
        HERE/"configs/contract_basis.md",HERE/"data/cpu_tests.json",HERE/"data/frozen_prefixes.json",
        HERE/"manifests/frozen_inputs.json"])
    input_lock=HERE/"manifests/cpu_input_lock.sha256"
    input_lock.write_text("".join(f"{hash_file(p)}  {p.relative_to(HERE)}\n" for p in lock_files))
    print(f"{len(paths)} upstream assets and {len(lock_files)} CPU/runner artifacts verified")


if __name__=="__main__":
    main()
