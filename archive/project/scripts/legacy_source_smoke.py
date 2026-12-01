"""Read-only-import smoke for the paper-era GPT and tokenizer using public Alex band-gap rows."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"repositories/SLICES/MatterGPT/bandgap/1_train_generate"))
from model import GPT, GPTConfig
from dataset import SliceDataset
from trainer import TrainerConfig

torch.set_num_threads(1)
torch.manual_seed(42)
data=ROOT/"data/raw/alex_crystalnn_bandgap_nonmetal_shuffled.csv"
rows=[]
vocab={">","<"}
with data.open() as f:
    for i,(s,g) in enumerate(csv.reader(f)):
        vocab.update(s.strip().split(" "))
        if i<40 and len(s.strip().split(" "))<128:
            rows.append((s.strip(),float(g)))
rows=rows[:8]
assert len(rows)==8
ds=SliceDataset(SimpleNamespace(debug=False),[s for s,_ in rows],sorted(vocab),397,[g for _,g in rows])
seq=[ds[i] for i in range(len(ds))]
x,y,prop=(torch.stack(s) for s in zip(*seq))
H=max(len(s.split()) for s,_ in rows)+1
x,y=x[:,:H],y[:,:H].contiguous()
model=GPT(GPTConfig(len(vocab),397,n_layer=2,n_embd=64,n_head=4,num_props=1,lstm=False))
opt=model.configure_optimizers(TrainerConfig(learning_rate=3.3e-4))
logits,loss,_,_=model(x,y,prop)
before=float(loss.item())
opt.zero_grad()
loss.backward()
norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1))
opt.step()
model.eval()
with torch.no_grad():
    after=float(model(x,y,prop)[1])
assert logits.shape==(8,H,len(vocab)) and all(math.isfinite(z) for z in (before,after,norm))
assert not torch.cuda.is_initialized()
modules={m:importlib.util.find_spec(m) is not None for m in ["hydra","pytorch_lightning","einops","chgnet","tensorflow","matgl","megnet"]}
print(json.dumps(dict(git="fe955afc2f5e782dcdff7ae47781ad3fd2a2b3ce",vocabulary=len(vocab),max_context=397,
      num_property_condition=1,examples=len(rows),test_tokens=H,logits_shape=list(logits.shape),parameters=sum(p.numel() for p in model.parameters()),
      one_update_ce_before=before,ce_after_eval=after,finite_gradient=norm,additional_packages_in_dev_env=modules),indent=2))
