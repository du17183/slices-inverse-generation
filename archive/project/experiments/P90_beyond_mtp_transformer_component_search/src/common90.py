from hashlib import sha256
from pathlib import Path

import core86
from core86 import read, dump, sha

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
OLD=EXP/"P86_large_scale_transformer_innovation_search"
PREV=EXP/"P88_adamtp_structure_aware_mechanism"
C=read(ROOT/"configs/protocol.json")
SEED=C["seed"]
AUTH=C["authorization"]
D=ROOT/"manifests"
ARMS=("MLE","K2","QKNorm","TalkingHeads","Sigmoid","SwiGLU","GEGLU","SwitchMoE","FineSharedMoE","DenseExperts",
      "NormFormer","SandwichLN","LayerScale","CoPE","FIRE","ALiBi","RoPE","CausalMoD","RecurrentDepth","FactorEmb","TieHead")
CARDS={m:(0 if i%2==0 else 6) for i,m in enumerate(ARMS)}

def bind_core():
    core86.OUT=ROOT
    core86.SEED=SEED
    core86.AUTH=AUTH|dict(training_cards=CARDS)
    core86.METHODS=ARMS
    core86.BOOT=C["bootstrap_reps"]
    core86.BOOT_SEED=C["bootstrap_seed"]
    core86.manifest.cache_clear()
    core86.roster.cache_clear()

def uid(*parts):
    return int.from_bytes(sha256(":".join(("P90-20261128-v1",*map(str,parts))).encode()).digest()[:8],"big")

def freeze(path,files):
    path.write_text("".join(f"{sha(f)}  {f.relative_to(ROOT)}\n" for f in sorted(files)))

def verify(path):
    for l in path.read_text().splitlines():
        h,f=l.split("  ",1)
        assert sha(ROOT/f)==h,(path,f)
