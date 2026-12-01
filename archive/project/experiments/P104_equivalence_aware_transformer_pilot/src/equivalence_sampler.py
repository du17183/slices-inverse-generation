"""Shared uniform epoch permutations and an independent, stateless view RNG."""
import hashlib
import random
import numpy as np
from common104 import canonical

SEEDS=(10401,10402,10403)
BATCH=32

def seed_for(*parts):
    s=canonical(["P104-20261129-v1",*parts])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"big")

def epoch_order(seed, count, epoch):
    return np.random.default_rng(seed_for("structure-order",seed,epoch)).permutation(count)

def view_index(seed, group, ordinal, size):
    return random.Random(seed_for("view-order",seed,group,ordinal)).randrange(size)

def view_for(row, dictionary, arm, seed, ordinal):
    if arm=="MLE":
        return row["ids"]
    if arm!="REVA":
        raise ValueError(arm)
    opts=dictionary.get(row["group"])
    return opts[view_index(seed,row["group"],ordinal,len(opts))] if opts else row["ids"]
