"""Load a strict P17 M1 state through the unchanged native MatterGPT."""
import csv

import torch
from core import build, tensors, vocab_for
from torch import nn

from common24 import HERE, P17, ROOT, digest, read

PLAN = read(HERE / "configs/design.json")
TASK, SEED = PLAN["task"], PLAN["seed"]


def load_m1(task, seed):
    model, original = build(task, seed, "M1", None)
    folder = P17 / "runs" / task / str(seed) / "M1"
    file = folder / "model.pt"
    receipt = read(folder / "training.json")
    run = read(folder / "config.json")
    content = digest(file)
    if content != receipt["weight_sha"] or run["training_seed"] != seed or run["task"] != task:
        raise ValueError("historical model identity mismatch")
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    return model, {"source": str(file.relative_to(ROOT)), "sha256": content,
                   "split": original["split_manifest_sha256"],
                   "parameters": sum(p.numel() for p in model.parameters())}


def data(split, task=TASK, seed=SEED):
    return tensors(split, task, seed)


def groups(split):
    with (ROOT / "data/metadata/structure_groups.csv").open() as handle:
        rows = [(int(r["row"]), r["group_id"]) for r in csv.DictReader(handle)
                if r["split"] == split and r["row"]]
    result = [group for idx, group in sorted(set(rows))]
    if len(set(result)) != len(result):
        raise ValueError("ambiguous Group ID")
    return result


def optimizer(model):
    parameters = {True: [], False: []}
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            parameters[isinstance(module, nn.Linear) and name == "weight"].append(param)
    assert sum(len(v) for v in parameters.values()) == len(list(model.parameters()))
    spec = PLAN["optimizer"]
    return torch.optim.AdamW(
        [{"params": parameters[True], "weight_decay": spec["weight_decay"]},
         {"params": parameters[False], "weight_decay": 0.}],
        lr=spec["lr"], betas=tuple(spec["beta"]), fused=True)


def eos_id(task=TASK, seed=SEED):
    return vocab_for(task, seed)["<"]
