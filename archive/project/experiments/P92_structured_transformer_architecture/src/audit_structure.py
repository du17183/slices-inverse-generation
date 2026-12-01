"""Audit real 415-token behavior with the frozen MatterGPT weights and D20000 parser."""
import inspect
from pathlib import Path
import time

import torch

import core82
from architecture86 import build as native
from core86 import dump, sha,read
from data45 import BOS, EOS, STOI, START, START_SHA
from models92 import Structured, METHODS, build, cache_for, full_state
from check92 import comparison

TOP=Path(__file__).resolve().parents[1]


def run():
    torch.set_num_threads(4)
    ref=native("MLE").base.eval()
    n=sum(x.numel() for x in ref.parameters())
    assert sha(START)==START_SHA and n==51370496
    original=Path(inspect.getfile(type(ref)))
    cache=Path(inspect.getfile(cache_for(ref).__class__))
    row=max(core82.rows(20000),key=lambda q:len(q["ids"]))
    sequence=[BOS,STOI["Si"],STOI["O"]] + [STOI[k] for k in ("0","1","+oo")]*138
    x=torch.tensor([sequence[:415]])
    p,s=torch.tensor([[-1.]]),torch.eye(7)[:1]
    assert x.size(1)==415
    source=dict(module=str(original), module_sha256=sha(original),kv=str(cache),kv_sha256=sha(cache),
                vocab=len(STOI),n_head=ref.config.n_head, n_embd=ref.config.n_embd,
                layers_per_stream=len(ref.blocks_1), nsym=ref.sym_nn.in_features, width=ref.block_size,
                actual_checkpoint=str(START),actual_checkpoint_sha256=START_SHA,
                maximum_authenticated_training_group=row["group"], group_len=len(row["ids"]),
                token_embedding_tied=ref.head.weight is ref.tok_emb.weight,
                native_params=n, streams=2,uses_flash_module=ref.uses_flash_attn)
    output={}
    for arm in METHODS:
        t=time.monotonic()
        model=build(arm).base.eval()
        with torch.no_grad():
            for q in model.structure.parameters():
                if not bool(q.abs().max()):
                    q.normal_(std=.003, generator=torch.Generator().manual_seed(921122))
        err=comparison(model,(x,p,s))
        assert err<1e-4, (arm,err)
        full=full_state(x,model.roles,model.endpoint,model.periods)
        assert full["good"].all()
        output[arm]=dict(logit_full_to_KV_max=err,positions=415,actual_pretrained_dimension=model.config.n_embd,
             actual_layers_per_stream=len(model.blocks_1),submitted_events=int(full["event"].sum()),
             added_params=sum(x.numel() for x in model.structure.parameters()),wall_s=time.monotonic()-t)
        print(arm,output[arm],flush=True)
    dump(TOP/"manifests/architecture_audit.json",source)
    dump(TOP/"manifests/actual_415_contract.json",output)


if __name__=="__main__":
    run()
