"""Causal FFN and attention transplants with unchanged SLICES sampling."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from architecture86 import build as baseline
from models90 import Cache90, Model90, SliceExpert, cache_for as prior_cache


def inherited_width(mlp):
    return mlp[0].in_features, mlp[0].out_features


class MassRouter(nn.Module):
    """Top-one expert with a fixed, input-dependent migration scale."""

    def __init__(self, mlp, shared):
        super().__init__()
        width, hidden = inherited_width(mlp)
        self.grouped = False
        self.has_shared = shared
        self.router = nn.Linear(width, 4, bias=False)
        nn.init.normal_(self.router.weight, std=.005)
        self.register_buffer("migration_weight", self.router.weight.detach().clone())
        cut = hidden // 2 if shared else 0
        self.shared = SliceExpert(mlp, 0, cut, True) if shared else None
        self.experts = nn.ModuleList([SliceExpert(mlp, cut, hidden, not shared) for _ in range(4)])
        self.dropout = deepcopy(mlp[3])
        self.last = None

    def forward(self, x):
        z = x.flatten(0, 1)
        logits = self.router(z).float()
        probs = logits.softmax(-1)
        selected = probs.argmax(-1)
        # No future or batch statistic enters an individual token's routing.
        prior = F.linear(z, self.migration_weight).float().softmax(-1)
        gain = (probs.gather(-1, selected[:, None]) / prior.gather(-1, selected[:, None])).clamp(.5, 1.5)
        usage = F.one_hot(selected, 4).float().mean(0)
        output = self.shared(z) if self.shared is not None else z.new_zeros(z.shape)
        for expert_id, expert in enumerate(self.experts):
            rows = torch.nonzero(selected == expert_id, as_tuple=True)[0]
            if rows.numel():
                values = expert(z.index_select(0, rows))
                values = values * gain.index_select(0, rows).to(values.dtype)
                output = output.index_add(0, rows, values.to(output.dtype))
        balance = 4 * (usage * probs.mean(0)).sum()
        entropy = -(probs * probs.clamp_min(1.e-20).log()).sum(-1).mean()
        self.last = selected.reshape(x.shape[:2]).detach()
        stats = dict(load=usage, entropy=entropy, prob=probs.mean(0), drops=z.new_zeros(()),
                     gain_mean=gain.detach().mean(), gain_at_limit=((gain==.5)|(gain==1.5)).float().mean())
        return self.dropout(output.reshape_as(x)), balance, stats


class WideFFN(nn.Module):
    """A fourfold wider single FFN with fixed mixing across copied units."""

    def __init__(self, mlp):
        super().__init__()
        d, h = inherited_width(mlp)
        self.wi = nn.Linear(d, 4*h)
        self.wo = nn.Linear(4*h, d)
        self.dropout = deepcopy(mlp[3])
        with torch.no_grad():
            self.wi.weight.copy_(mlp[0].weight.repeat(4,1))
            self.wi.bias.copy_(mlp[0].bias.repeat(4))
            perturbation = torch.randn((4,d,h)) * 0.0001
            perturbation -= perturbation.mean(dim=0)
            self.wo.weight.copy_((mlp[2].weight[None] / 4 + perturbation).transpose(0,1).reshape(d,4*h))
            self.wo.bias.copy_(mlp[2].bias)

    def forward(self, x):
        return self.dropout(self.wo(F.gelu(self.wi(x))))


class PrefixSlotFFN(nn.Module):
    """One causal exponentially weighted prefix slot per expert and token."""

    def __init__(self, mlp):
        super().__init__()
        d, h = inherited_width(mlp)
        self.grouped = False
        self.router = nn.Linear(d, 4, bias=False)
        nn.init.normal_(self.router.weight, std=.005)
        self.experts = nn.ModuleList([SliceExpert(mlp,i*h//4,(i+1)*h//4,True) for i in range(4)])
        self.native = deepcopy(mlp)
        # Use a common dropout after the interpolation.
        self.native[3] = nn.Identity()
        self.dropout = deepcopy(mlp[3])
        self.mix = nn.Parameter(torch.zeros(()))
        self.slot_state = None
        self.last = None

    def forward(self, x):
        logits = self.router(x).float()
        weight = logits.clamp(-8,8).double().exp()
        product = weight[..., None] * x.double().unsqueeze(-2)
        if self.slot_state is None:
            numerator = product.cumsum(1)
            denominator = weight.cumsum(1)
        else:
            assert x.shape[1] == 1
            numerator = self.slot_state.get("numerator",0) + product
            denominator = self.slot_state.get("denominator",0) + weight
            self.slot_state.update(numerator=numerator,denominator=denominator)
        summary = (numerator / denominator[...,None]).to(x.dtype)
        distribution = logits.softmax(-1)
        outputs = torch.stack([expert(summary[:,:,i]) for i,expert in enumerate(self.experts)],dim=-2)
        mixed = (outputs * distribution[...,None].to(outputs.dtype)).sum(-2)
        original = self.native(x)
        value = original + self.mix.to(original.dtype)*(mixed-original)
        self.last = distribution.argmax(-1).detach()
        entropy = -(distribution*distribution.clamp_min(1.e-20).log()).sum(-1).mean()
        return self.dropout(value), distribution.new_zeros(()), dict(
            load=distribution.mean((0,1)),entropy=entropy,prob=distribution.mean((0,1)),drops=distribution.new_zeros(()))


class Model91(Model90):
    def install(self, method):
        if method == "DenseExperts":
            super().install(method)
            return
        super().install("native")
        self.method = method
        for stream, layers in enumerate((self.blocks_1,self.blocks_2)):
            for i, layer in enumerate(layers):
                extra=self.adapters[stream][i]
                if i==7 and method=="DenseWide":
                    layer.mlp=WideFFN(layer.mlp)
                if i==7 and method in {"SwitchMass","SharedResidual","CausalSoft"}:
                    extra.router = PrefixSlotFFN(layer.mlp) if method=="CausalSoft" else MassRouter(layer.mlp,method=="SharedResidual")
                    layer.mlp=nn.Identity()
                if i>=6 and method=="QKNormLate":
                    extra.mix=nn.Parameter(torch.zeros(()))
                    extra.log_temp=nn.Parameter(torch.full((layer.attn.n_head,),math.log(8.)))
                if i>=6 and method=="TalkPostLate":
                    extra.post=nn.Parameter(torch.eye(layer.attn.n_head))

    def block(self,h,layer,e,key,cache,pos):
        router=getattr(e,"router",None)
        if isinstance(router,PrefixSlotFFN):
            router.slot_state=None if cache is None else cache.locals.setdefault(key,{})
        return super().block(h,layer,e,key,cache,pos)

    def attention(self,q,k,v,a,e,key,pos,keys):
        if self.method!="TalkPostLate" or not hasattr(e,"post"):
            return super().attention(q,k,v,a,e,key,pos,keys)
        if keys is not None:
            raise ValueError("Expected ordinary causal mask")
        i=torch.arange(q.shape[-2],device=q.device) if pos is None else torch.tensor([pos],device=q.device)
        j=torch.arange(k.shape[-2],device=q.device)
        logits=(EMAIL_REDACTED(-2,-1))/math.sqrt(q.shape[-1])
        probability=logits.masked_fill(i[:,None]<j[None,:],-torch.inf).float().softmax(-1)
        mixing=e.post.to(probability.dtype)
        mixed=torch.einsum("bhqk,ih->biqk",probability,mixing)
        if self.capture is not None:
            detached=probability.detach()
            h=F.normalize(detached.flatten(2),dim=-1)
            pair=EMAIL_REDACTED(-2,-1)
            n=h.shape[1]
            self.capture[f"{key}/attention"]=dict(
                normalized_head_similarity=float(((pair.sum((-2,-1))-n)/(n*(n-1))).mean()),
                entropy=float(-(detached*detached.clamp_min(1.e-30).log()).sum(-1).mean()),
                condition_mass=float(detached[...,1:,0].mean()),
                freeze_mix_deviation=float((mixing-torch.eye(n,device=q.device)).norm()))
        return F.dropout(mixed.to(v.dtype),a.attn_drop.p,training=self.training)@v

    def active_parameters(self,total):
        if self.method in {"SwitchMass","SharedResidual"}:
            for blocks in self.adapters:
                e=blocks[7].router.experts[0]
                total-=3*sum(w.numel() for w in e.parameters())
            return total
        if self.method=="CausalSoft":
            return total
        return super().active_parameters(total)


def build(method):
    m=baseline("K2" if method=="K2" else "MLE")
    if method in {"MLE","K2","Frozen"}:
        return m
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(900129 if method=="DenseExperts" else 910129)
        net=Model91(m.base.config)
        net.load_state_dict(m.base.state_dict(),strict=True)
        net.install(method)
        m.base=net
    return m


class SlotCache(Cache90):
    def __init__(self, base):
        super().__init__(base)
        self.locals={}


def cache_for(base):
    return SlotCache(base) if isinstance(base, Model91) and base.method=="CausalSoft" else prior_cache(base)
