import hashlib
import importlib.metadata as meta
import json
import os
import socket
import sys
from pathlib import Path
import torch
import slices
import slices.core as slicecore
import slices.relax_backends as relax

out = Path("audit")
up = Path(os.environ["UPSTREAM"])
bank = Path(os.environ["BANK"])

def info(p):
    p = Path(p)
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return {"path":str(p),"bytes":p.stat().st_size,"sha256":h.hexdigest()}

def package(name):
    try:
        return meta.version(name)
    except meta.PackageNotFoundError:
        return None

def save(filename, obj):
    with (out/filename).open('x') as f:
        json.dump(obj,f,indent=2)
        f.write('\n')

save("environment.json", dict(host=socket.gethostname(),python=sys.version,python_path=sys.executable,
    torch=torch.__version__,cuda_toolkit=torch.version.cuda, packages={p:package(p) for p in
    ("slices","nequip","ase","pymatgen","networkx","scipy","spglib","flash-attn")},
    source_slices_tag=(out/'upstream_tag.txt').read_text().strip(),
    commit=(out/'upstream_commit.txt').read_text().strip(), git_status=(out/'upstream_git_status.txt').read_text(),
    imports=dict(slices=slices.__file__,core=slicecore.__file__,relax=relax.__file__),
    amfr_backend="NequIP OAM-L 0.1 (L init/optimization/evaluation); native collapse fallback S 0.1 then L energy; measured TorchScript CUDA on GPU4"))
base=up/'MatterGPT'
save("dataset_manifest.json",dict(files=[info(p) for p in [base/"raw_mp20_dataset_mini.csv",base/"0_dataset/train_data.csv",base/"0_dataset/val_data.csv",base/"0_dataset/cifs_filtered.json",Path("amfr/profiling/cohort.jsonl")]],
    train_rows=1906,validation_rows=477,mp20_mini_rows=2573,amfr_development=100,amfr_validation=400,amfr_test_used=False,
    note="Public packaged MP-20 mini derivative, not the full publisher Alex-20 training corpus."))
save("checkpoint_manifest.json",dict(
    PGCD_formal_checkpoint=None,
    version_matched_author_checkpoint_status="NOT_FOUND",
    author_HF={"url":"https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json","architecture":"GPT", "vocab":132,"block_size":397,"n_layer":12,"n_embd":768},
    required_config=info(base/"1_train_generate/model/eform_bandgap.ini"),
    required_vocab=info(base/"1_train_generate/model/eform_bandgap_vocab.json"),
    local_reference=info(bank/"results/baseline/formal_train/model/eform_bandgap.pt"),
    local_reference_origin="project retraining from scratch on the upstream mini data, not an author-published checkpoint",
    nequip_packages=[info(os.environ["SLICES_NEQUIP_MODEL_S"]),info(os.environ["SLICES_NEQUIP_MODEL_L"])],
    sources=[info(base/f"1_train_generate/{x}.py") for x in ("model","dataset","generate","train","trainer")]+
            [info(up/f"src/slices/{x}.py") for x in ("core","relax_backends")]+[info(base/"2_decode/workflow/script.py")]))
gpu_lines=[x.split(", ") for x in (out/'gpu_host_preflight.txt').read_text().splitlines() if x.startswith(("3, GPU-","4, GPU-"))]
save("gpu_inventory.json",dict(preflight=(out/'gpu_host_preflight.txt').read_text().splitlines()[0],
    records=[dict(index=int(x[0]),uuid=x[1],pci=x[2],name=x[3],memory_used=x[4],memory_total=x[5],utilization=x[6],
                  power=x[7],mode=x[8],active_processes=[]) for x in gpu_lines],
    assignments={"3":"PGCD","4":"AMFR"}, process_mapping="CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=3 or 4; one logical cuda:0",raw="gpu_host_preflight.txt"))
