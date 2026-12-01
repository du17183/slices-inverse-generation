"""MatterGPT port of the author TOP training branch, with isolated sequence padding."""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model27 import model, read_weight
from study50 import PLAN, START


def proximities(labels, vocab, window):
    """Author training kernel convention: labels already shifted and d < W."""
    labels = np.asarray(labels)
    output = np.full((len(labels), vocab), -np.inf, dtype=np.float16)
    nearest = np.full(vocab, len(labels) + window, dtype=np.int32)
    for pos in range(len(labels) - 1, -1, -1):
        token = labels[pos]
        if 0 <= token < vocab:
            nearest[token] = pos
        distance = nearest - pos
        valid = distance < window
        output[pos, valid] = window - distance[valid]
    return output


def pad_targets(targets, width):
    output = np.full((len(targets), width, targets[0].shape[-1]), -np.inf, dtype=np.float16)
    for i, rows in enumerate(targets):
        output[i, :len(rows)] = rows
    return torch.from_numpy(output)


def probabilities(target):
    valid = target.isfinite().any(-1)
    target = target.float().masked_fill(~valid.unsqueeze(-1), 0)
    return target.softmax(-1).masked_fill(~valid.unsqueeze(-1), 0)


def listnet(prediction, target, reduction="mean"):
    losses = -(probabilities(target) * prediction.float().log_softmax(-1)).sum(-1)
    if reduction == "none":
        return losses
    return losses.sum() / target.isfinite().any(-1).sum().clamp_min(1)


class TOP(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = model()
        self.base.load_state_dict(read_weight(START), strict=True)
        self.extra = nn.Linear(self.base.head.in_features, self.base.head.out_features, bias=False)
        nn.init.normal_(self.extra.weight, std=PLAN["top_init_sd"])

    def forward(self, x, prop, sym):
        hidden = []

        def observe(_, args):
            hidden.append(args[0])

        with self.base.head.register_forward_pre_hook(observe):
            logits = self.base(x, prop=prop, sym=sym)[0]
        assert len(hidden) == 1 and hidden[0].size(1) == x.size(1) + 1
        return logits, self.extra(hidden[0][:, 1:])

    @contextmanager
    def deployment(self):
        yield self.base
