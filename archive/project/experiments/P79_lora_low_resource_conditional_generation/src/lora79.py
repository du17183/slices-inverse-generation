"""Standard zero-initialized LoRA on the native MatterGPT attention and FFN projections."""
import math

import torch
from torch import nn
from arch46 import Replica

from common79 import ARMS, OPTIONS

BLOCKS = ("blocks_1", "blocks_2")
PROJECTIONS = ("attn.query", "attn.key", "attn.value", "attn.proj", "mlp.0", "mlp.2")


class LoRALinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise TypeError("LoRA requires the native separate Linear projection")
        self.linear = linear
        rank = OPTIONS["rank"]
        self.scale = OPTIONS["alpha"] / rank
        self.dropout = nn.Dropout(OPTIONS["adapter_dropout"])
        self.a = nn.Parameter(linear.weight.new_empty(rank, linear.in_features))
        self.b = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.linear(x) + self.scale * ((self.dropout(x) @ self.a.T) @ self.b.T)

    @torch.no_grad()
    def merged(self):
        self.linear.weight.add_((self.b.float() @ self.a.float()) * self.scale)
        return self.linear


def adapters(model):
    for group in BLOCKS:
        for i, block in enumerate(getattr(model.base, group)):
            for projection in PROJECTIONS:
                parent, attr = projection.split(".")
                yield f"base.{group}.{i}.{projection}", getattr(block, parent), attr


def make(arm):
    mode, task, _ = ARMS[arm]
    model = Replica("M3" if task == "K2" else "M1", 42)
    if mode == "lora":
        model.base.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(790428)
            for _, parent, name in adapters(model):
                setattr(parent, name, LoRALinear(getattr(parent, name)))
    return model


def merge(model):
    if model.training:
        raise ValueError("Merge is only valid in evaluation mode")
    for _, parent, name in adapters(model):
        layer = getattr(parent, name)
        if not isinstance(layer, LoRALinear):
            raise TypeError("Expected all 96 LoRA projections")
        setattr(parent, name, layer.merged())


def parameter_manifest(model):
    params = {}
    for name, p in model.named_parameters():
        if name.startswith("extra."):
            kind = "k2_auxiliary"
        elif name.endswith((".a", ".b")):
            kind = "lora"
        elif name.startswith(("base.prop_nn.", "base.sym_nn.")):
            kind = "condition"
        else:
            kind = "other_native"
        params[name] = dict(shape=list(p.shape), elements=p.numel(), trainable=p.requires_grad, group=kind)
    return params


def saved_parameters(model, arm):
    if ARMS[arm][0] == "full":
        return model.state_dict()
    return {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}


def load_parameters(model, arm, state):
    expected = set(saved_parameters(model, arm))
    if expected != state.keys():
        raise ValueError(f"Checkpoint key mismatch for {arm}: {expected ^ state.keys()}")
    result = model.load_state_dict(state, strict=ARMS[arm][0] == "full")
    if result.unexpected_keys or set(result.missing_keys) != set(model.state_dict()).difference(expected):
        raise ValueError(f"Unexpected state restoration result for {arm}")


def adapter_count(model):
    return sum(isinstance(getattr(parent, name), LoRALinear) for _, parent, name in adapters(model))
