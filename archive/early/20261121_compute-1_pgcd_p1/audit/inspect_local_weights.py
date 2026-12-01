"""Audit local candidates by provenance, checksums, and tensor headers on CPU."""
from configparser import ConfigParser
import hashlib
import json
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

bank = Path("@DIAGNOSTIC_ROOT@")
ref_path = bank / "upstream/MatterGPT/1_train_generate/model/eform_bandgap_vocab.json"
ref_vocab = json.loads(ref_path.read_text())["stoi"]
side_source = {
    "baseline": "Local original GPU smoke or full training from scratch in results/baseline",
    "p15_20261120": "Local clean training in P1.5; original M1-Reserve uses clean_baseline_gpu seed 42",
    "p16_20261120": "Local clean training in P1.6; P1.7 Reserve uses training seeds 43, 44, 45",
    "runtime": "HTS band-gap predictor. Separate physical-property evaluator, never MatterGPT",
}


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


roots = tuple(bank / s for s in ("results/baseline","p15_20261120/results/p15","p16_20261120/results/p16","runtime/assets/bandgap"))
files={file for d in roots for file in d.rglob("*.pt")}
out=[]
for weight in sorted(files):
    rel=weight.relative_to(bank)
    group="baseline" if rel.parts[0]=="results" else rel.parts[0]
    info=dict(path=str(weight),size=weight.stat().st_size,sha256=sha(weight),provenance=side_source[group],
              publisher_available=False)
    ini=weight.with_suffix(".ini")
    fs=[weight.with_name(weight.stem+"_vocab.json")]
    c=ConfigParser()
    if ini.is_file():
        c.read(ini)
        info["configuration"]=dict(c["ModelParameters"])
        info["config_sha256"]=sha(ini)
    for f in fs:
        if f.is_file():
            lab=json.loads(f.read_text())["stoi"]
            info.update(vocabulary_sha256=sha(f),vocabulary_exact=lab==ref_vocab,vocabulary_size=len(lab))
    try:
        with FakeTensorMode():
            state=torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
        fields=("tok_emb.weight","pos_emb","head.weight","sym_nn.weight","prop_nn.weight","linear.weight")
        info["tensor_metadata"]={k:list(state[k].shape) for k in fields if k in state and hasattr(state[k],"shape")}
        info["n_tensor_keys"]=sum(isinstance(v,torch.Tensor) for v in state.values())
    except (RuntimeError,TypeError,ValueError) as e:
        info["tensor_metadata_error"]=f"{type(e).__name__}: {e}"
    info["verdict"]="REJECTED_NONAUTHOR" if group!="runtime" else "OUT_OF_SCOPE_PROPERTY_MODEL"
    out.append(info)
with open("audit/local_weight_candidates.json","x") as f:
    json.dump(out,f,indent=2)
