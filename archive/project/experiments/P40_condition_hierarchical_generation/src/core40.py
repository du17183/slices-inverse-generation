"""Bound paths and numerical interfaces for frozen condition diagnostics."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from core38 import ROOT,EXP,P26,STOI,VOCAB,BOS,EOS,WINDOW,N,csv_out,digest,dump,read,probabilities
from constraints import Grammar
from prefix_graph import PrefixGraph

HERE=Path(__file__).resolve().parents[1]
DATA,RUN=HERE/"data",HERE/"runs"
P27=EXP/"P27_pretrain_transfer"
P28=EXP/"P28_fudge_mbr"
P38=EXP/"P38_token_level_diversity_attribution"
INPUTS=P27/"data_manifest"
BASE=EXP/"baseline_eform_seed42"
SECOND=P27/"runs/42/T0/model.pt"
SYMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
VALUES={"T20":-2.,"T15":-1.5,"T10":-1.,"T05":-.5}
MODES=("C0","C2")


def seed_for(*parts):
    return int(hashlib.sha256(("P40:seed:"+":".join(map(str,parts))).encode()).hexdigest()[:15],16)


def prepare_vocab():
    g=Grammar(STOI)
    assert len(g.indices)==20 and len(VOCAB)==183 and WINDOW==415
    return g


def token_events(words,g):
    graph=PrefixGraph(g,distances=False)
    mapped=[]
    for word in words:
        row=graph.feed(word)
        mapped.append({"AtomNode":"Node","EndpointU":"U","EndpointV":"V","PeriodicEdgeLabel":"periodic",
          "SymmetryHeader":"Header","EOS":"EOS","EOS_INCOMPLETE":"EOS"}.get(row.role,"Other"))
    return mapped,graph


def net_weights(kind,device):
    import infer
    from model import MatterGPT,MatterGPTConfig
    prov=read(DATA/"frozen_inputs.json")
    if kind=="raw":
        p=BASE/"baseline.pt"
    else:
        assert kind=="standardized"
        p=SECOND
    assert digest(p)==prov["checkpoints"][kind]["sha256"]
    cfg=read(BASE/"config.yaml")["params"]
    cfg["use_flash_attn"]=False
    m=MatterGPT(MatterGPTConfig(**cfg))
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return m.eval().requires_grad_(False).to(device)


def condition_input(kind,energy,stats):
    energy=np.asarray(energy)
    if kind=="raw":
        return energy
    return (energy-stats["mean"])/stats["sd"]


def vocab_read_csv(p):
    import csv
    with p.open(newline="") as f:
        return list(csv.DictReader(f))
