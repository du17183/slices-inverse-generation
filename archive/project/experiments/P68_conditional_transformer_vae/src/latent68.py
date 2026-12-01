"""Standard conditional Gaussian VAE with a scoped latent decoder input."""
from contextlib import contextmanager
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from model27 import model

DIM = 32


def kl_gaussian(qmean, qlog, pmean, plog):
    qmean, qlog, pmean, plog = [a.float() for a in (qmean, qlog, pmean, plog)]
    return .5 * ((qlog - plog).exp() + (qmean - pmean).square() * (-plog).exp() - 1 + plog - qlog)


class LatentModel(nn.Module):
    def __init__(self, base=None, mean=0., sd=1.):
        super().__init__()
        self.base = model() if base is None else base
        width = self.base.tok_emb.embedding_dim
        self.register_buffer('normalization', torch.tensor([mean, sd], dtype=torch.float32))
        self.encoder_tokens = deepcopy(self.base.tok_emb)
        self.encoder_positions = nn.Parameter(self.base.pos_emb.detach().clone())
        self.encoder_blocks = deepcopy(self.base.blocks_1[:2])
        self.encoder_norm = nn.LayerNorm(width)
        self.q_input = nn.Sequential(nn.Linear(width + 8, 256), nn.GELU())
        self.p_input = nn.Sequential(nn.Linear(8, 256), nn.GELU())
        self.q_mean, self.q_log = nn.Linear(256, DIM), nn.Linear(256, DIM)
        self.p_mean, self.p_log = nn.Linear(256, DIM), nn.Linear(256, DIM)
        self.proj = nn.Linear(DIM, width, bias=False)
        nn.init.normal_(self.proj.weight, std=.01)
        for layer in (self.q_log, self.p_log):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def condition(self, prop, sym):
        return torch.cat(((prop - self.normalization[0]) / self.normalization[1], sym), -1)

    def prior(self, prop, sym, stochastic=True):
        h = self.p_input(self.condition(prop, sym))
        return self.p_mean(h).float(), self.p_log(h).float().clamp(-8, 4) if stochastic else None

    def posterior(self, y, prop, sym, stochastic=True):
        keep = y.ne(-100)
        h = self.encoder_tokens(y.masked_fill(~keep, 0)) + self.encoder_positions[:, :y.shape[1]]
        for layer in self.encoder_blocks:
            attn = layer.attn
            b, t, d = h.shape
            norm = layer.ln1(h)
            def split(x):
                return x.reshape(b, t, attn.n_head, d // attn.n_head).transpose(1, 2)
            score = F.scaled_dot_product_attention(
                split(attn.query(norm)), split(attn.key(norm)), split(attn.value(norm)),
                attn_mask=keep[:, None, None, :], is_causal=False,
                dropout_p=attn.attn_drop.p if self.training else 0.)
            h = h + attn.resid_drop(attn.proj(score.transpose(1, 2).reshape(b,t,d)))
            h = h + layer.mlp(layer.ln2(h))
        summary = (self.encoder_norm(h) * keep[..., None]).sum(1) / keep.sum(1, keepdim=True)
        a = self.q_input(torch.cat((summary, self.condition(prop, sym)), -1))
        return self.q_mean(a).float(), self.q_log(a).float().clamp(-8, 4) if stochastic else None

    @contextmanager
    def bind(self, z):
        if z is None:
            yield
            return
        delta = self.proj(z)
        def add(module, args, output):
            assert output.ndim == 3 and output.shape[1] == 1
            assert output.shape[0] == delta.shape[0]
            return output + delta[:, None].to(output.dtype)
        handle = self.base.prop_nn.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()

    def decode(self, x, prop, sym, z=None):
        with self.bind(z):
            return self.base(x, prop=prop, sym=sym)[0]


def seq_nll(logits, y):
    return F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100, reduction='none').sum(-1)
