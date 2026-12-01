import os
import shutil
import subprocess
from datetime import datetime

import modal

app = modal.App("dgrammar-bench")

_BASE_PIP = [
    "torch>=2.0",
    "transformers==4.52.2",
    "accelerate>=0.30",
    "numpy",
    "frozendict",
    "jsonschema",
    "datasets==2.21.0",
    "setuptools<75",
    "maturin",
    "huggingface_hub",
]

_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential")
    .pip_install(*_BASE_PIP)
)

_cd_image = (
    _base_image
    .pip_install("llguidance>=1.6")
    .run_commands(
        "git clone https://github.com/eth-sri/constrained-diffusion.git @LOCAL_PATH@/constrained-diffusion && "
        "git -C @LOCAL_PATH@/constrained-diffusion checkout 268235989f7bfb342b31db27f56d3c1466cb6adc && "
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && "
        ". @LOCAL_PATH@/.cargo/env && "
        "cd @LOCAL_PATH@/constrained-diffusion/rustformlang_bindings && "
        "rm -rf target/wheels && "
        "maturin build --release && "
        "pip install target/wheels/*.whl && "
        "cd @LOCAL_PATH@/constrained-diffusion && pip install -e .",
    )
)


_igcd_image = (
    _cd_image
    .add_local_file("runner/run_igcd.py", "@LOCAL_PATH@/run_igcd.py")
    .add_local_file("jsb_dataset.py", "@LOCAL_PATH@/jsb_dataset.py")
)

_vanilla_image = (
    _cd_image
    .add_local_file("runner/run_vanilla.py", "@LOCAL_PATH@/run_vanilla.py")
    .add_local_file("jsb_dataset.py", "@LOCAL_PATH@/jsb_dataset.py")
)

_lave_image = (
    _base_image
    .pip_install("llguidance>=1.6", "stopit")
    .add_local_file("lave.patch", "@LOCAL_PATH@/lave.patch", copy=True)
    .run_commands(
        "git clone https://github.com/zhangyitonggg/CD4dLLM.git @LOCAL_PATH@/CD4dLLM && "
        "git -C @LOCAL_PATH@/CD4dLLM checkout cb1736fa74fcb6a6e0b54e4fea5fba7128cfb49e && "
        "git -C @LOCAL_PATH@/CD4dLLM apply @LOCAL_PATH@/lave.patch && "
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && "
        ". @LOCAL_PATH@/.cargo/env && "
        "cd @LOCAL_PATH@/CD4dLLM/rustformlang_bindings && "
        "maturin build --release && "
        "pip install target/wheels/*cp312*.whl && "
        "cd @LOCAL_PATH@/CD4dLLM && pip install -e .",
    )
    .add_local_file("runner/run_lave.py", "@LOCAL_PATH@/run_lave.py")
    .add_local_file("jsb_dataset.py", "@LOCAL_PATH@/jsb_dataset.py")
)

RESULTS_VOL = modal.Volume.from_name("dgrammar-results", create_if_missing=True)

_COMMON_FN_KW = dict(timeout=7200, volumes={"/results": RESULTS_VOL})


def _run_and_save(script: str, args: list, pythonpath: str, out_fname: str):

    local_file = f"@LOCAL_PATH@/results/{out_fname}"
    out_file = f"/results/{out_fname}"

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    if os.path.exists(out_file):
        os.remove(out_file)

    result = subprocess.run(
        ["python", f"@LOCAL_PATH@/{script}", *args],
        capture_output=True,
        text=True,
        cwd="@LOCAL_PATH@",
        env={
            "PATH": "@LOCAL_PATH@/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": "@LOCAL_PATH@",
            "PYTHONPATH": pythonpath,
        },
    )
    print(result.stdout[-5000:] if result.stdout else "")
    if result.stderr:
        print("STDERR:", result.stderr[-2000:])

    try:
        shutil.copy2(local_file, out_file)
        print(f"Saved to {out_file}")
    except FileNotFoundError:
        print(f"Result file not found: {local_file}")

    return result.stdout[-5000:] if result.stdout else result.stderr[-2000:]


def _chunk_fname(method: str, run_id: str, tag: str, dataset: str,
                 seed: int, steps: int, offset: int) -> str:
    folder = f"{method}/{run_id}_{tag}" if tag else f"{method}/{run_id}"
    ds_safe = dataset.replace("/", "_")
    sfx = f"_off{offset}" if offset > 0 else ""
    return f"{folder}/{ds_safe}_s{seed}_t{steps}{sfx}.jsonl"




@app.function(image=_lave_image, gpu="B200", **_COMMON_FN_KW)
def run_lave(seed: int, limit: int, offset: int, steps: int,
             dataset: str, instance_timeout: int, model_name: str, run_id: str):
    tag = ""
    short = model_name.split("/")[-1].lower().replace("-instruct", "")
    if "llada" not in short:
        tag = short
    fname = _chunk_fname("lave", run_id, tag, dataset, seed, steps, offset)
    return _run_and_save(
        "run_lave.py",
        [str(seed), str(limit), dataset, str(steps), str(offset),
         str(instance_timeout), fname, model_name],
        "@LOCAL_PATH@:@LOCAL_PATH@/CD4dLLM",
        fname,
    )


@app.function(image=_igcd_image, gpu="B200", **_COMMON_FN_KW)
def run_igcd(seed: int, limit: int, offset: int, steps: int,
             dataset: str, instance_timeout: int, model_name: str, run_id: str):
    short = model_name.split("/")[-1].lower().replace("-instruct", "")
    tag = "" if "llada" in short else short
    fname = _chunk_fname("igcd", run_id, tag, dataset, seed, steps, offset)
    return _run_and_save(
        "run_igcd.py",
        [str(seed), str(limit), dataset, str(steps), str(offset),
         str(instance_timeout), fname, model_name],
        "@LOCAL_PATH@:@LOCAL_PATH@/constrained-diffusion",
        fname,
    )


@app.function(image=_vanilla_image, gpu="B200", **_COMMON_FN_KW)
def run_vanilla(seed: int, limit: int, offset: int, steps: int,
                dataset: str, model_name: str, run_id: str):
    short = model_name.split("/")[-1].lower().replace("-instruct", "")
    tag = "" if "llada" in short else short
    fname = _chunk_fname("vanilla", run_id, tag, dataset, seed, steps, offset)
    return _run_and_save(
        "run_vanilla.py",
        [str(seed), str(limit), dataset, str(steps), str(offset), fname, model_name],
        "@LOCAL_PATH@:@LOCAL_PATH@/constrained-diffusion",
        fname,
    )


@app.local_entrypoint()
def main(
    method: str = "lave",
    seed: int = 0,
    total: int = 272,
    steps: int = 128,
    chunks: int = 2,
    dataset: str = "jsonschema",
    instance_timeout: int = 120,
    model_name: str = "GSAI-ML/LLaDA-8B-Instruct",
):

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    chunk_size = (total + chunks - 1) // chunks
    print(f"Running {method} ({run_id}) on {chunks} chunk(s): {dataset}, "
          f"seed={seed}, T={steps}, total={total}, chunk_size={chunk_size}")

    handles = []
    for i in range(chunks):
        offset = i * chunk_size
        limit = min(chunk_size, total - offset)
        if limit <= 0:
            break
        print(f"  Chunk {i}: offset={offset}, limit={limit}")
        if method == "lave":
            h = run_lave.spawn(seed, limit, offset, steps, dataset,
                                instance_timeout, model_name, run_id)
        elif method == "igcd":
            h = run_igcd.spawn(seed, limit, offset, steps, dataset,
                               instance_timeout, model_name, run_id)
        elif method == "vanilla":
            h = run_vanilla.spawn(seed, limit, offset, steps, dataset, model_name, run_id)
        else:
            raise ValueError(f"Unknown method: {method} (choose lave/igcd/vanilla)")
        handles.append(h)

    for i, handle in enumerate(handles):
        result = handle.get()
        print(f"\n{'='*60}\n=== Chunk {i} ===\n{'='*60}")
        print(result)
