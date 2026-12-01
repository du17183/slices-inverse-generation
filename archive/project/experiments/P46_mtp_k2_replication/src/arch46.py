"""Reuse P45 K=2 loss and topology with explicit per-run independent initialization."""
import torch
from torch import nn

from mtp45 import Architecture, WideResidual, loss
from study46 import head_seed


class Replica(Architecture):
    def __init__(self, arm, seed):
        super().__init__("M3K2" if arm in ("M3","M3T") else "M1")
        if arm == "M2":
            self.arm = "M2"
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(head_seed(seed))
                self.extra.append(WideResidual(512))
        elif self.k == 2 and seed != 42:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(head_seed(seed))
                head = self.extra[0]
                head.apply(self.base._init_weights)
                for layer in (head.attn.proj, head.mlp[2]):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        elif arm == "M0":
            self.arm = "M0"
