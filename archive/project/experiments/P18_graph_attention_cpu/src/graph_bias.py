"""Relation codes for additive causal attention using only the query's prefix."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prefix_graph import INFINITE, PrefixGraph

DISTANCE_BUCKETS=("unobserved","same_node","one_hop","two_hops","three_or_more","different_components")


class RelationTape:
    def __init__(self,grammar,capacity=417):
        self.prefix=PrefixGraph(grammar)
        self.nodes=np.full((capacity,2),-1,dtype=np.int16)
        self.edge_ids=np.full(capacity,-1,dtype=np.int16)

    def feed(self,word):
        entity=self.prefix.feed(word)
        if entity.node is not None and entity.node<len(self.prefix.g.indices):
            self.nodes[entity.index,0]=entity.node
        if entity.role=="PeriodicEdgeLabel":
            self.nodes[entity.index,:]=entity.endpoints
        if entity.edge is not None:
            self.edge_ids[entity.index]=entity.edge
        return entity

    def row(self):
        """Return one immutable uint8 distance and relation row."""
        p=self.prefix
        i=len(p.entities)-1
        n=i+1
        r=np.zeros((n,2),dtype=np.uint8)
        q=self.nodes[i]
        chosen=q[q>=0]
        if not len(chosen) or p.phase=="unknown":
            return r
        keys=self.nodes[:n]
        clipped=np.maximum(keys,0)
        valid=(keys>=0).any(1)
        distances=p.distance[chosen[:,None,None],clipped[None,:,:]]
        reduced=np.where(keys[None,:,:]>=0,distances,INFINITE).min(axis=(0,2))
        r[:,0]=np.where(valid,np.where(reduced>=INFINITE,5,np.minimum(4,reduced+1)),0)
        edge_id=self.edge_ids[i]
        shared=(edge_id>=0 and edge_id<len(p.edges))
        if shared:
            r[:,1]=(self.edge_ids[:n]==edge_id).astype(np.uint8)
        image=p.translated[chosen[:,None,None],clipped[None,:,:]]
        r[:,1]+=2*np.any(image&(keys[None,:,:]>=0),axis=(0,2)).astype(np.uint8)
        return r


def relation_codes(grammar,words):
    tape=RelationTape(grammar,capacity=len(words))
    result=np.zeros((len(words),len(words),2),dtype=np.uint8)
    for i,word in enumerate(words):
        tape.feed(word)
        result[i,:i+1]=tape.row()
    return result


class PrefixBias(nn.Module):
    """Two per-head lookup tables, with fixed zero for the unknown categories."""
    def __init__(self,heads,periodic=True):
        super().__init__()
        self.heads=heads
        self.distance=nn.Parameter(torch.zeros(heads,5))
        self.edge=nn.Parameter(torch.zeros(heads,3)) if periodic else None

    def forward(self,codes):
        if codes.ndim!=4 or codes.shape[1]!=codes.shape[2] or codes.shape[3]!=2:
            raise ValueError("Expected [batch,positions,positions,relation_channels]")
        code=codes.long()
        lookup=F.pad(self.distance,(1,0))
        result=lookup[:,code[...,0]].permute(1,0,2,3)
        if self.edge is not None:
            lookup=F.pad(self.edge,(1,0))
            result=result+lookup[:,code[...,1]].permute(1,0,2,3)
        future=torch.ones(codes.shape[1:3],dtype=torch.bool,device=codes.device).triu(diagonal=1)
        result.masked_fill_(future,float("-inf"))
        return result


def attention(q,k,v,bias,codes,enabled=True):
    if not enabled:
        return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
    return F.scaled_dot_product_attention(q,k,v,attn_mask=bias(codes),dropout_p=0.)
