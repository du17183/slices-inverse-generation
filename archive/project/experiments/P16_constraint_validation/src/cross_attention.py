"""Independent condition-memory adapter for the frozen MatterGPT architecture."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionEncoder(nn.Module):
    def __init__(self, properties, width, sym_width=7):
        super().__init__()
        self.property_count = properties
        self.scalar = nn.Linear(1, width)
        self.property_type = nn.Embedding(properties, width)
        self.symmetry = nn.Linear(sym_width, width)
        self.symmetry_type = nn.Parameter(torch.zeros(width))

    def forward(self, properties, symmetry, padding=None):
        if properties.ndim != 2 or properties.shape[1] != self.property_count:
            raise ValueError("Expected one scalar per property and request")
        if symmetry.shape != (len(properties), self.symmetry.in_features):
            raise ValueError("Crystal-system condition has the wrong shape")
        if padding is None:
            padding = torch.zeros_like(properties, dtype=torch.bool)
        if padding.shape != properties.shape or padding.dtype != torch.bool:
            raise ValueError("Memory padding must be a boolean mask on property tokens")
        scalars = properties.masked_fill(padding, 0)
        if not torch.isfinite(scalars).all() or not torch.isfinite(symmetry).all():
            raise ValueError("Nonfinite active condition")
        kinds = torch.arange(self.property_count, device=properties.device)
        p = self.scalar(scalars.unsqueeze(-1)) + self.property_type(kinds)[None]
        s = self.symmetry(symmetry)[:, None] + self.symmetry_type
        mask = torch.cat((padding, torch.zeros_like(padding[:, :1])), dim=1)
        return torch.cat((p, s), dim=1), mask


class CrossAttentionAdapter(nn.Module):
    def __init__(self, base, width, heads, property_count):
        super().__init__()
        self.base = base
        self.encoder = ConditionEncoder(property_count, width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.query_norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 1)

    def original_hidden(self, tokens, prop, sym):
        """Follow the native dual causal streams up to the unchanged LM head."""
        b, t = tokens.shape
        if t > self.base.block_size:
            raise ValueError("Exhausted native context")
        types = self.base.type_emb
        ids = torch.ones_like(tokens)
        embedded = self.base.drop(self.base.tok_emb(tokens) + self.base.pos_emb[:, :t] + types(ids))
        mode = tokens.new_zeros((b, 1))
        p = self.base.prop_nn(prop.unsqueeze(1)) + types(mode)
        s = self.base.sym_nn(sym).unsqueeze(1) + types(mode + 2)
        p = torch.cat((p, embedded), dim=1)
        s = torch.cat((s, embedded), dim=1)
        attn = []
        for layer in self.base.blocks_1:
            p, weights = layer(p)
            attn.append(weights)
        for layer in self.base.blocks_2:
            s, weights = layer(s)
            attn.append(weights)
        hidden = self.base.ln_f(self.base.linear(torch.cat((p, s), dim=-1)))
        return hidden, attn, embedded

    def adapt(self, hidden, memory, padding):
        query = self.query_norm(hidden)
        change = self.attention(query, memory, memory, key_padding_mask=padding, need_weights=False)[0]
        gate = self.gate(hidden).sigmoid()
        return hidden + gate * change, gate

    def forward(self, tokens, targets=None, prop=None, sym=None, *, enabled=False, padding=None):
        if not enabled:
            return self.base(tokens, targets=targets, prop=prop, sym=sym)
        hidden, native_attention, embedded = self.original_hidden(tokens, prop, sym)
        memory, mask = self.encoder(prop, sym, padding)
        hidden, _ = self.adapt(hidden, memory, mask)
        logits = self.base.head(hidden)[:, 1:]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss, native_attention, embedded
