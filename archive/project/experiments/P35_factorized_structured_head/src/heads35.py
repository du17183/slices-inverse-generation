"""Keep the original role gate and replace only the selected conditional distribution."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from syntax35 import DESIGN, STOI, VOCAB

NODE_IDS = [STOI[str(i)] for i in range(20)]
TAU_IDS = [i for i, word in enumerate(VOCAB) if len(word) == 3 and set(word) <= set("-o+")]
ARMS = ("H0", "H0-fit", "H1", "H2", "H3", "H4")


class Head(nn.Module):
    def __init__(self, arm, weight):
        super().__init__()
        self.arm = arm
        self.register_buffer("native", weight.detach().clone())
        self.register_buffer("node_ids", torch.tensor(NODE_IDS))
        self.register_buffer("tau_ids", torch.tensor(TAU_IDS))
        n_vocab, hidden = weight.shape
        d = DESIGN["key_width"]
        self.scale = math.sqrt(d)
        structured = hidden*d*2+(hidden+d)*d+(hidden+2*d)*len(TAU_IDS)
        if arm == "H0-fit":
            self.flat = nn.Parameter(weight.clone())
        elif arm == "H1":
            self.u = nn.Linear(hidden,len(NODE_IDS),bias=False)
            self.v = nn.Linear(hidden,len(NODE_IDS),bias=False)
            with torch.no_grad():
                self.u.weight.copy_(weight[NODE_IDS])
                self.v.weight.copy_(weight[NODE_IDS])
        elif arm in ("H2","H3"):
            self.key = nn.Linear(hidden,d,bias=False)
            self.u = nn.Linear(hidden,d,bias=False)
            self.v = nn.Linear(hidden+d,d,bias=False)
            if arm == "H3":
                self.tau = nn.Linear(hidden+2*d,len(TAU_IDS),bias=False)
        elif arm == "H4":
            rank = round(structured/(hidden+n_vocab))
            self.down = nn.Linear(hidden,rank,bias=False)
            self.up = nn.Linear(rank,n_vocab,bias=False)
            nn.init.zeros_(self.up.weight)
        elif arm != "H0":
            raise ValueError(f"unknown output head {arm}")

    def forward(self,h,nodes,routes,legal,selected,visible):
        z = F.linear(h,self.flat if self.arm == "H0-fit" else self.native)
        if self.arm == "H4":
            return z + self.up(self.down(h))
        if self.arm in ("H0","H0-fit"):
            return z
        predictions = z.clone()
        keys = self.key(nodes) if self.arm in ("H2","H3") else None
        for role in (1,2,3) if self.arm == "H3" else (1,2):
            batch, time = torch.where(routes == role)
            ids = self.tau_ids if role == 3 else self.node_ids
            support = legal[batch,time][:,ids]
            if not batch.numel():
                continue
            if not support.any(dim=1).all():
                raise ValueError("routed an event without a legal completion")
            n = visible[batch,time]
            visible_nodes = torch.arange(len(NODE_IDS),device=h.device)[None] < n[:,None]
            if role != 3 and (support & ~visible_nodes).any():
                raise ValueError("candidate list contains an undeclared node")
            query = h[batch,time]
            if self.arm == "H1":
                scores = (self.u if role == 1 else self.v)(query)
            elif role == 1:
                scores = torch.einsum("bd,bnd->bn",self.u(query),keys[batch].masked_fill(~visible_nodes[...,None],0))/self.scale
            else:
                u = selected[batch,time,0]
                if ((u < 0) | (u >= n)).any():
                    raise ValueError("no causal first endpoint for this event")
                if role == 2:
                    q = self.v(torch.cat((query,keys[batch,u]),dim=1))
                    scores = torch.einsum("bd,bnd->bn",q,keys[batch].masked_fill(~visible_nodes[...,None],0))/self.scale
                else:
                    v = selected[batch,time,1]
                    if ((v < 0) | (v >= n)).any():
                        raise ValueError("no causal second endpoint for this event")
                    scores = self.tau(torch.cat((query,keys[batch,u],keys[batch,v]),dim=1))
            original = z[batch[:,None],time[:,None],ids[None]]
            old_mass = original.masked_fill(~support,-torch.inf).logsumexp(dim=1,keepdim=True)
            new_norm = scores.masked_fill(~support,-torch.inf).logsumexp(dim=1,keepdim=True)
            replacement = torch.where(support,scores+old_mass-new_norm,original)
            predictions[batch[:,None],time[:,None],ids[None]] = replacement
        return predictions
