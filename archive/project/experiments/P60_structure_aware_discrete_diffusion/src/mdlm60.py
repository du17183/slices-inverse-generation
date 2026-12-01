"""SUBS absorbing diffusion, adapted from the pinned MDLM equations.

MDLM upstream copyright and Apache-2.0 license are in official_repositories/mdlm.
The canonical SLICES PAD is an external, non-diffused slot.
"""
import torch
from torch import nn
import torch.nn.functional as F

from data60 import PAD, MASK, WIDTH


def noise(t):
    moved=.999*t
    survival=1-moved
    return -torch.log1p(-moved), .999/survival, moved


def time_sample(n,device,generator):
    jitter=torch.rand(n,device=device,generator=generator)
    return .001+.999*(jitter+torch.arange(n,device=device))/n


def corrupt(ids,t,generator):
    _,_,moved=noise(t)
    eligible=ids!=PAD
    hidden=(torch.rand(ids.shape,device=ids.device,generator=generator)<moved[:,None]) & eligible
    return ids.masked_fill(hidden,MASK),hidden


def subs(logits,xt):
    model=F.log_softmax(logits.float(),dim=-1) # mask index is outside the clean head
    target=F.one_hot(xt.clamp(max=PAD),PAD+1).bool()
    deterministic=torch.full_like(model,-1e6).masked_fill(target,0)
    return torch.where((xt==MASK).unsqueeze(-1),model,deterministic)


def diffusion_loss(logits,clean,hidden,t):
    # -log p_theta on corrupted real slots, multiplied by sigma'/expm1(sigma).
    # Copy-locked positions contribute exactly zero by SUBS.
    nll=F.cross_entropy(logits.float().transpose(1,2),clean,reduction="none")
    return (nll*hidden/t[:,None]).sum()/(clean!=PAD).sum()


def reverse_prob(t,s):
    if not 0<=s<t<=1:
        raise ValueError("Reverse steps require 0 <= s < t <= 1")
    return (t-s)/t


class TransformerBlock(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.heads=heads
        self.in_norm=nn.LayerNorm(width)
        self.out_norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.out=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.Linear(width,4*width),nn.GELU(approximate="tanh"),nn.Linear(4*width,width))

    def forward(self,h,valid):
        batch,length,width=h.shape
        q,k,v=self.qkv(self.in_norm(h)).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],is_causal=False)
        h=h+self.out(out.transpose(1,2).reshape(batch,length,width))
        return h+self.ff(self.out_norm(h))


class Denoiser(nn.Module):
    def __init__(self,width=256,depth=6,heads=4):
        super().__init__()
        self.emb=nn.Embedding(MASK+1,width)
        self.pos=nn.Parameter(torch.zeros(WIDTH,width))
        self.blocks=nn.ModuleList(TransformerBlock(width,heads) for _ in range(depth))
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,PAD+1,bias=False)
        self.condition=nn.Sequential(nn.Linear(1,width),nn.SiLU(),nn.Linear(width,width))
        self.apply(self._init)
        nn.init.normal_(self.pos,std=.02)
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self,ids,condition=None):
        valid=ids!=PAD
        h=self.emb(ids)+self.pos[:ids.shape[1]]
        if condition is not None:
            h=h+self.condition(condition[:,None])[:,None,:]
        for layer in self.blocks:
            h=layer(h,valid)
        return self.head(self.norm(h))


@torch.no_grad()
def inpaint(model,ids,positions,steps,rng,banned,condition=None):
    """DDPM posterior with fixed inpainting boundary and finite-grid endpoint cleanup."""
    if torch.any(positions & (ids==PAD)) or torch.any(ids==MASK) or steps<1:
        raise ValueError("Invalid inpainting boundary")
    seq=ids.masked_fill(positions,MASK)
    for i in range(steps):
        t=1-i/steps
        s=1-(i+1)/steps
        curr=seq==MASK
        logits=model(seq,condition).float()
        logits[...,list(banned)]=-torch.inf
        # Use a fixed random tape shape across masks. One draw for the posterior's
        # copy/reveal branch and one for the categorical clean-token branch.
        gate=torch.rand(seq.shape,device=seq.device,generator=rng)<reverse_prob(t,s)
        probs=logits.softmax(-1)
        cdf=probs.cumsum(-1)
        last=max(i for i in range(cdf.size(-1)) if i not in banned)
        cdf[...,last:]=1.0
        u=torch.rand(seq.shape,device=seq.device,generator=rng)
        proposed=torch.searchsorted(cdf.contiguous(),u.unsqueeze(-1).contiguous(),right=True).squeeze(-1)
        seq=torch.where(gate & curr,proposed,seq)
    assert not torch.any(seq==MASK) and torch.equal(seq[~positions],ids[~positions])
    return seq
