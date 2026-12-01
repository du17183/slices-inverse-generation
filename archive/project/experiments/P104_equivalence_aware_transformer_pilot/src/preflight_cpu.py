import math
import os

from common104 import *
from equivalence_sampler import view_for

import torch
from arch46 import Replica
from data45 import STOI
import train79
from equivalent_view_validator import TOKENS
from sample30 import decode,package
from generate86 import cache_for
import guarded_cpu96
import proxy97
import match97
import evaluate101
import numpy as np

assert os.environ["CUDA_VISIBLE_DEVICES"]==""
contract=load(M/"training_contract.json")
assert STOI==TOKENS
raw=load(asset(81,"manifests/D20000_rows.json"))
options=load(D/"P104_training_views_token_ids.json")
model=Replica("M1",42)
assert sum(p.numel() for p in model.parameters())==51370496
assert not torch.cuda.is_initialized()
assert "reconstruction" in str(guarded_cpu96.__file__) or "backend_repair" in str(guarded_cpu96.__file__)
for seed in contract["seeds"]:
    path=D/f"training_order_{seed}.npy"
    order=np.load(path)
    assert order.shape==(625,32) and sorted(order.flatten().tolist())==list(range(20000))
    assert sha(path)==contract["schedules"][str(seed)]["tape_sha256"]
    for arm in ("MLE","REVA"):
        data=[dict(r,ids=view_for(r,options,arm,seed,ix)) for ix,r in enumerate(raw[j] for j in order[0])]
        from data45 import batch
        x,y,role,p,s,_=batch(data)
        assert int(y.ne(-100).sum())==sum(len(raw[j]["ids"])-1 for j in order[0])
        assert p.shape==(32,1) and s.shape==(32,7) and x.shape==y.shape==role.shape
s=load(D/"baseline.json")["summary"]
assert s["n"]==238 and abs(s["delta_token"]-2.6586106486997814)<1e-10
assert not torch.cuda.is_initialized()
save(M/"P104_cpu_gate.json",dict(status="PASS_MAIN_ARMS",n_parameters=51370496,torch=torch.__version__,
      pytorch_cuda_initialized=False,weight_checked_cpu=True,neural_forward=False,
      reshape_and_padding_pass=True,freeze_contract_sha=sha(M/"training_contract.json"),
      c2_source_sha=sha(Path(decode.__code__.co_filename)),canonical="BLOCKED_OPTIONAL",ecml="THEORY_ONLY"))
