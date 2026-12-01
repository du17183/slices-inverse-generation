"""Cache CPU native hidden states at exactly the LM head boundary."""
import argparse
import hashlib
import json
import time

import torch
from torch.nn import functional as F

from core import SYSTEMS, vocab_for
from model24 import load_m1
from syntax35 import BOS, EOS, HERE, STOI, DESIGN, read_records, digest


def input_batch(rows):
    size = max(len(r["features"]) for r in rows)
    ids = torch.full((len(rows), size), EOS, dtype=torch.int64)
    for i, r in enumerate(rows):
        words = [f["id"] for f in r["features"]]
        ids[i, :len(words)] = torch.tensor([BOS] + words[:-1])
    props = torch.tensor([[row["energy"]] for row in rows], dtype=torch.float32)
    systems = F.one_hot(torch.tensor([SYSTEMS.index(row["system"]) for row in rows]), 7).float()
    return ids, props, systems


def selection(records):
    return sorted(records, key=lambda row: hashlib.sha256(
        ("P35-train-v1:" + row["group"]).encode()).digest())[:DESIGN["train_groups"]]


@torch.inference_mode()
def capture(seed, threads):
    torch.set_num_threads(threads)
    start = time.monotonic()
    receipt = json.loads((HERE / "data/mapping_receipt.json").read_text())
    if receipt["failures"] or receipt["design_sha"] != digest(HERE / "config/design.json"):
        raise RuntimeError("failed frozen grammar or design identity")
    model, identity = load_m1(DESIGN["task"], seed)
    model.eval().requires_grad_(False)
    if vocab_for(DESIGN["task"],seed) != STOI:
        raise RuntimeError("full token ID mismatch")
    output = HERE / "cache" / str(seed)
    output.mkdir(exist_ok=False)
    weight = model.head.weight.detach().clone()
    captured = []
    handle = model.head.register_forward_pre_hook(lambda _, args: captured.append(args[0]))

    def evaluate(x, prop, sym):
        captured.clear()
        logits = model(x, prop=prop, sym=sym)[0]
        # Native model's flat head receives a fused property/crystal-system tensor
        # plus a condition-only row before the shifted token queries.
        h = captured[0][:, 1:]
        difference = (F.linear(h, weight) - logits).abs().max().item()
        if len(captured) != 1 or h.shape[1] != x.shape[1] or difference > DESIGN["causal_atol"]:
            raise RuntimeError(f"native logits failed replay, max difference {difference}")
        return h, logits, difference

    diff = 0.
    for split in ("train", "val"):
        rows = read_records(split)
        if split == "train":
            rows = selection(rows)
        groups = {}
        for begin in range(0, len(rows), 12):
            batch = sorted(rows, key=lambda row:len(row["features"]))[begin:begin+12]
            x, prop, sym = input_batch(batch)
            hidden, _, parity = evaluate(x, prop, sym)
            diff = max(diff, parity)
            for i, row in enumerate(batch):
                h = hidden[i, :len(row["features"])].contiguous().clone()
                node_keys = h[row["node_positions"]]
                groups[row["group"]] = (h, node_keys)
        torch.save(groups, output / f"{split}.pt")
        print(seed, split, len(groups), time.monotonic()-start, flush=True)

    future = []
    rows = sorted(rows, key=lambda row: (-len(row["features"]),row["group"]))[:8]
    x, prop, sym = input_batch(rows)
    for i, row in enumerate(rows):
        base_x = x[i:i+1, :len(row["features"])]
        base, z, _ = evaluate(base_x, prop[i:i+1], sym[i:i+1])
        queries = [(role,next(f["pos"] for f in row["features"] if f["role"] == role))
                   for role in (1,2,3)]
        queries.append((4,next(f["pos"] for f in row["features"]
                               if f["token_type"] == "node" and f["route"] == 1)))
        for role,t in queries:
            changed = base_x.clone()
            changed[:,t+1:] = (changed[:,t+1:] + 31) % len(STOI)
            ph, pz, _ = evaluate(changed, prop[i:i+1], sym[i:i+1])
            keys = [n for n in row["node_positions"] if n <= t]
            future.append(dict(group=row["group"], t=t, role=role,
                               h=base[0,t].clone(), z=z[0,t].clone(), nodes=base[0,keys].clone(),
                               future_h=ph[0,t].clone(), future_z=pz[0,t].clone(),
                               future_nodes=ph[0,keys].clone(), original=base_x[0].clone(),
                               mutated=changed[0].clone(), past_max=(base[:,:t+1]-ph[:,:t+1]).abs().max().item()))
    handle.remove()
    torch.save({"weight":weight, "future":future}, output / "model_head_and_causality.pt")
    ident = dict(identity, seed=seed, device="cpu", model_training=False, backprop_steps=0,
                 n_train=DESIGN["train_groups"], max_native_logit_error=diff,
                 future_queries=len(future), max_future_past_error=max(f["past_max"] for f in future),
                 runtime_seconds=time.monotonic()-start)
    (output/"receipt.json").write_text(json.dumps(ident,indent=2)+"\n")
    print(ident, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=DESIGN["checkpoint_seeds"])
    p.add_argument("--threads",type=int,default=6)
    args=p.parse_args()
    capture(args.seed,args.threads)
