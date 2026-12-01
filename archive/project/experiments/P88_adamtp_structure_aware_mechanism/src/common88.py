"""P88 root, seed and private authorization."""
from hashlib import sha256
from pathlib import Path

import core86
from core86 import dump, read, sha

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "P87_positive_transformer_candidate_replication"
P86 = ROOT.parent / "P86_large_scale_transformer_innovation_search"
CFG = read(ROOT / "configs/protocol.json")
SEED = CFG["seed"]
ARMS = tuple(CFG["arms"])
AUTH = CFG["authorization"]
CARDS = CFG["train_cards"]
ROLES = tuple(CFG["role_order"])
WARM = CFG["warmup"]
CAP = CFG["cost_caps_seconds"]

def bind_core():
    core86.OUT = ROOT
    core86.SEED = SEED
    core86.AUTH = AUTH | {"training_cards": CARDS}
    core86.METHODS = ARMS
    core86.BOOT = CFG["boot_reps"]
    core86.BOOT_SEED = CFG["boot_seed"]
    core86.manifest.cache_clear()
    core86.roster.cache_clear()

def uid(*fields):
    tag = ":".join(("P88-20261128-v1", *map(str, fields)))
    return int.from_bytes(sha256(tag.encode()).digest()[:8], "big")

def verify(file, parent=ROOT):
    for line in file.read_text().splitlines():
        expect, name = line.split("  ", 1)
        assert sha(parent / name) == expect, (file, name)

def freeze(file, files, parent=ROOT):
    file.write_text("".join(f"{sha(f)}  {f.relative_to(parent)}\n" for f in sorted(files)))
