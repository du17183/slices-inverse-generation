"""Causal event and reference models for the existing 183-token checkpoint."""
from math import sqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from architecture86 import build as historical
from constraints import ELEMENTS, LABELS
from data45 import START_SHA, STOI, EOS
from kv import KVDecoder
from model import MatterGPT

METHODS = ("PRA", "HET", "FEPT", "PSCT")
MAX_NODES = 20
EVENTS = 160
NODE_IDS = tuple(STOI[str(i)] for i in range(MAX_NODES))
OTHER, NODE, ENDPOINT, PERIOD, STOP = range(5)


def tables():
    roles, endpoints, periods = [OTHER] * len(STOI), [-1] * len(STOI), [[False]*3 for _ in STOI]
    for word, i in STOI.items():
        if word in ELEMENTS:
            roles[i] = NODE
        elif word in LABELS:
            roles[i] = PERIOD
            periods[i] = [char != "o" for char in word]
        elif i in NODE_IDS:
            roles[i] = ENDPOINT
            endpoints[i] = int(word)
        elif i == EOS:
            roles[i] = STOP
    return torch.tensor(roles), torch.tensor(endpoints), torch.tensor(periods)


def visible(role, index, n, phase):
    partial_index = phase != 0
    return ((role == ENDPOINT) & (index < n) & partial_index) | ((role == PERIOD) & ~partial_index)


def full_state(x, role_table, index_table, periods):
    role, endpoint = role_table[x], index_table[x]
    atom = role == NODE
    n = atom.long().cumsum(1)
    body = (n > 0) & ~atom
    shifted = body.long().cumsum(1)
    phase = shifted.remainder(3)
    declaration = atom & (shifted == 0)
    checks = visible(role, endpoint, n, phase)
    invalid = ((shifted > 0) & ~(checks & body)) | (n > MAX_NODES) | (role == STOP)
    good = invalid.long().cumsum(1) == 0
    edge = good & body & (phase == 0)
    complete = good & (declaration | edge)
    count = edge.long().cumsum(1)
    axes = ((periods[x] & edge.unsqueeze(-1)).long().cumsum(1) > 0).sum(-1)
    first = atom.long().argmax(1)
    return dict(n=n, phase=phase, good=good, edge=edge, event=complete, count=count, axes=axes, first=first)


class IncrementalState:
    def __init__(self, x):
        z = torch.zeros_like(x)
        self.n, self.shifted, self.count = z.clone(), z.clone(), z.clone()
        self.ok = torch.ones_like(x, dtype=torch.bool)
        self.axes = torch.zeros((*x.shape, 3), device=x.device, dtype=torch.bool)

    def append(self, x, model):
        role, endpoint = model.roles[x], model.endpoint[x]
        atom = role == NODE
        self.n = self.n + atom.long()
        body = (self.n > 0) & ~atom
        self.shifted = self.shifted + body.long()
        phase = self.shifted.remainder(3)
        valid = visible(role, endpoint, self.n, phase)
        self.ok = self.ok & ~(((self.shifted > 0) & ~(valid & body)) | (self.n > MAX_NODES) | (role == STOP))
        edge = self.ok & body & (phase == 0)
        self.count = self.count + edge.long()
        self.axes = self.axes | (model.periods[x] & edge.unsqueeze(-1))
        return dict(n=self.n, phase=phase, good=self.ok, edge=edge, declare=self.ok & atom & (self.shifted == 0), count=self.count,
                    axes=self.axes.sum(-1))


def dense(width, out, zero=False):
    layer = nn.Linear(width, out, bias=False)
    if zero:
        nn.init.zeros_(layer.weight)
    return layer


class Events(nn.Module):
    width, heads = 96, 4

    def __init__(self, d):
        super().__init__()
        self.down = dense(d, self.width)
        self.position = nn.Embedding(EVENTS, self.width)
        self.norm = nn.LayerNorm(self.width)
        self.qkv = dense(self.width, self.width * 3)
        self.combine = dense(self.width, self.width)
        self.ff = nn.Sequential(nn.LayerNorm(self.width), dense(self.width, self.width*2), nn.GELU(), dense(self.width*2, self.width))
        self.up = dense(self.width, d, zero=True)

    def project(self, e):
        return tuple(t.unflatten(-1, (self.heads, self.width//self.heads)).transpose(1, 2)
                     for t in self.qkv(self.norm(e)).chunk(3, dim=-1))

    def result(self, e, value):
        a = e + self.combine(value.transpose(1, 2).reshape_as(e))
        return a + self.ff(a)

    def forward(self, h, meta):
        v = self.down(h)
        old1 = F.pad(v, (0, 0, 1, 0))[:, :-1]
        old2 = F.pad(v, (0, 0, 2, 0))[:, :-2]
        e = torch.where(meta["edge"].unsqueeze(-1), (old2+old1+v)/3., v)
        has = meta["event"]
        count = has.long().cumsum(1)
        idx = (count-1).clamp_min(0)  # Actual maximum is 20+floor((415-21)/3)<160.
        n = min(h.shape[1], EVENTS)
        dest = v.new_zeros((len(h), n, self.width)).scatter_add(1, idx.unsqueeze(-1).expand_as(v), e*has.unsqueeze(-1))
        dest = dest + self.position.weight[:n].to(dest.dtype)
        q, k, value = self.project(dest)
        out = self.result(dest, F.scaled_dot_product_attention(q, k, value, is_causal=True))
        read = out.gather(1, idx.unsqueeze(-1).expand_as(v)) * (count > 0).unsqueeze(-1)
        return h + self.up(read)

    def append(self, h, meta, cache, position):
        e = self.down(h)
        if "last" not in cache:
            cache["last"] = (torch.zeros_like(e), torch.zeros_like(e))
            cache["n"] = torch.zeros(len(e), 1, dtype=torch.long, device=e.device)
            cache["read"] = torch.zeros_like(e)
        a, b = cache["last"]
        dest = torch.where(meta["edge"].unsqueeze(-1), (a+b+e)/3., e)
        cache["last"] = (b, e)
        yes = meta["edge"] | meta["declare"]
        n = cache["n"]
        slot = n.clamp_max(EVENTS-1)
        dest = dest + self.position(slot).to(dest.dtype)
        q, k, value = self.project(dest)
        if "k" not in cache:
            shape = (len(h), self.heads, EVENTS, self.width//self.heads)
            cache["k"], cache["v"] = k.new_zeros(shape), value.new_zeros(shape)
        index = slot[:, None, :, None].expand_as(k)
        for name, new in (("k", k), ("v", value)):
            buf = cache[name]
            buf.scatter_(2, index, torch.where(yes[:, None, :, None], new, buf.gather(2,index)))
        max_slots = min(position, EVENTS)
        allowed = torch.arange(max_slots, device=h.device)[None, :] <= n
        cur = self.result(dest, F.scaled_dot_product_attention(q, cache["k"][:,:,:max_slots], cache["v"][:,:,:max_slots],
                          attn_mask=allowed[:,None,None,:]))
        cache["n"] = n + yes.long()
        cache["read"] = torch.where(yes.unsqueeze(-1), cur, cache["read"])
        return h + self.up(cache["read"])


class Pointer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = 96
        self.key = dense(d, self.d)
        self.query = dense(d, self.d)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -10.)

    def combine(self, h, z, keys, meta, node_ids):
        n, good, phase = (meta[f] for f in ("n","good","phase"))
        # U can compete with further node declarations or EOS, while V follows a visible U.
        route = good & (n > 0) & (phase != 2)
        labels = torch.arange(MAX_NODES, device=h.device)[None, None]
        support = labels < n.unsqueeze(-1)
        safe = support | (~route.unsqueeze(-1) & (labels == 0))
        scores = (self.query(h) @ keys.transpose(1, 2)).float()/sqrt(self.d)
        ptr = F.log_softmax(scores.masked_fill(~safe,-torch.inf), dim=-1)
        gate = self.gate(h).float()
        z = z.float()
        normalizer = z.logsumexp(-1, keepdim=True)
        log_keep = F.logsigmoid(-gate)
        current = z + log_keep
        native_nodes = current.index_select(-1,node_ids)
        mixed_nodes = torch.logaddexp(native_nodes, normalizer + F.logsigmoid(gate) + ptr)
        mixed = current.scatter(-1, node_ids.expand_as(mixed_nodes), mixed_nodes)
        return torch.where(route.unsqueeze(-1), mixed, z)

    def forward(self, h, z, meta, node_ids):
        pos = (meta["first"][:,None] + torch.arange(MAX_NODES,device=h.device)[None,:]).clamp_max(h.shape[1]-1)
        keys = self.key(h.gather(1, pos.unsqueeze(-1).expand(-1,-1,h.shape[-1])))
        return self.combine(h, z, keys, meta, node_ids)

    def append(self, h, z, meta, cache, node_ids):
        if "keys" not in cache:
            cache["keys"] = h.new_zeros((len(h),MAX_NODES,self.d))
        keys = cache["keys"]
        value = self.key(h).to(keys.dtype)
        supported = meta["declare"].unsqueeze(-1)
        index = (meta["n"]-1).clamp(0,MAX_NODES-1).unsqueeze(-1).expand_as(value)
        keys.scatter_(1, index, torch.where(supported, value, keys.gather(1,index)))
        return self.combine(h,z,keys,meta,node_ids)


class Factor(nn.Module):
    def __init__(self, d, group_map):
        super().__init__()
        rank = 40
        self.phase = nn.Embedding(3, rank)
        self.stem = dense(d, rank)
        self.role_gate = dense(rank, 5, zero=True)
        self.value = dense(rank, len(STOI), zero=True)
        # Preserve the original 183-token vocabulary, including polysemous header/index tokens.
        self.groups = tuple(tuple(torch.where(group_map == group)[0].tolist()) for group in range(5))

    def forward(self, h, z, meta, group_table):
        a = F.gelu(self.stem(h)+self.phase(meta["phase"]))
        z = z.float()
        v = z+self.value(a).float()
        terms = torch.stack([z[..., ids].logsumexp(-1)-v[..., ids].logsumexp(-1)
                             for ids in self.groups], dim=-1)
        role = terms + self.role_gate(a).float()
        logits = v + role.index_select(-1,group_table)
        return torch.where(meta["good"].unsqueeze(-1), logits, z)


class PrefixAffine(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.inp = dense(7, 64)
        self.affine = dense(64, d*2, zero=True)

    def forward(self, h, meta):
        phase = F.one_hot(meta["phase"],3)
        info = torch.cat((phase, meta["n"].unsqueeze(-1)/20, meta["count"].unsqueeze(-1)/140,
                          meta["axes"].unsqueeze(-1)/3, meta["good"].unsqueeze(-1)),dim=-1).to(h.dtype)
        gain, offset = self.affine(F.gelu(self.inp(info))).chunk(2,dim=-1)
        return h+(h*gain.tanh()+offset)*meta["good"].unsqueeze(-1)


class Structured(MatterGPT):
    def install(self, method):
        self.method = method
        self.enabled = True
        roles, endpoints, periods = tables()
        for k, v in (("roles",roles),("endpoint",endpoints),("periods",periods),("node_ids",torch.tensor(NODE_IDS))):
            self.register_buffer(k,v,persistent=False)
        d = self.config.n_embd
        self.structure = {"PRA":lambda:Pointer(d), "HET":lambda:Events(d), "FEPT":lambda:Factor(d, roles),
                          "PSCT":lambda:PrefixAffine(d)}[method]()

    def forward(self, x, targets=None, prop=None, sym=None):
        if not self.enabled:
            return super().forward(x, targets, prop, sym)
        b,t=x.shape
        if not 0<t<=self.block_size:
            raise ValueError("Causal context length exhausted")
        embed = self.drop(self.tok_emb(x)+self.pos_emb[:,:t]+self.type_emb(torch.ones_like(x)))
        typ=x.new_zeros((b,1))
        p = self.prop_nn(prop.unsqueeze(1) if prop.ndim==2 else prop)+self.type_emb(typ)
        s = self.sym_nn(sym).unsqueeze(1)+self.type_emb(typ+2)
        h, s, att = torch.cat((p,embed),dim=1), torch.cat((s,embed),dim=1), []
        for layer in self.blocks_1:
            h, w=layer(h)
            att.append(w)
        for layer in self.blocks_2:
            s, w=layer(s)
            att.append(w)
        hidden=self.ln_f(self.linear(torch.cat((h,s),dim=-1)))[:,1:]
        meta=full_state(x,self.roles,self.endpoint,self.periods)
        logits=self.logits(hidden,meta)
        loss=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1),ignore_index=-100) if targets is not None else None
        return logits,loss,att,embed

    def logits(self, h, meta, cache=None, position=None):
        m, head = self.method, self.structure
        if m == "HET":
            h = head(h,meta) if cache is None else head.append(h,meta,cache,position)
        elif m == "PSCT":
            h = head(h,meta)
        z = self.head(h)
        if m == "PRA":
            z = head(h,z,meta,self.node_ids) if cache is None else head.append(h,z,meta,cache,self.node_ids)
        elif m == "FEPT":
            z = head(h,z,meta,self.roles)
        return z


class StructuredCache(KVDecoder):
    def __init__(self, base):
        super().__init__(base)
        self.secondary={"structure":{}}
        self.state = None

    def __call__(self, tokens, prop, sym):
        self.word = tokens[:,-1:]
        return super().__call__(tokens,prop,sym)

    def streams(self, h, s, position):
        for i, layer in enumerate(self.base.blocks_1,start=1):
            h=self.step_block(h,layer,0,i,position)
        for i, layer in enumerate(self.base.blocks_2,start=1):
            s=self.step_block(s,layer,1,i,position)
        hidden=self.base.ln_f(self.base.linear(torch.cat((h,s),-1)))
        if position==0 or not self.base.enabled:
            return self.base.head(hidden)
        if self.state is None:
            self.state=IncrementalState(self.word)
        meta=self.state.append(self.word,self.base)
        return self.base.logits(hidden,meta,self.secondary["structure"],position)


def build(method, seed=9201):
    model=historical("MLE")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base=Structured(model.base.config)
        base.load_state_dict(model.base.state_dict(),strict=True)
        base.install(method)
    model.base=base
    return model


def cache_for(base):
    return StructuredCache(base) if isinstance(base,Structured) else KVDecoder(base)


def install_generation(seed):
    import generate86, validation86
    from core86 import sha
    native=generate86.model_for
    generate86.cache_for=cache_for
    validation86.cache_for=cache_for

    @torch.inference_mode()
    def model_for(config, disable=False):
        method=config["method"]
        if method not in METHODS:
            return native(config,disable)
        path=Path(config["path"])
        assert sha(path)==config["sha256"]
        payload=torch.load(path,map_location="cpu",weights_only=True)
        assert (payload["step"],payload["seed"],payload["arm"],payload["source_sha256"])==(config["step"],seed,method,START_SHA)
        net=build(method,seed)
        net.load_state_dict(payload["model"],strict=True)
        return net.base.cuda().eval()

    generate86.model_for=model_for
    batch=generate86.batch

    def packet(base,grammar,rows,phase,key,config,mode):
        out=batch(base,grammar,rows,phase,key,config,mode)
        scope=f"P92:{seed}:{phase}:{key}"
        for item, row in zip(out["records"],rows,strict=True):
            assert item["request_id"]==row["request_id"]
            item.update(sample_id=f"{scope}:{row['candidate_id']:04d}",block=f"{scope}:{row['batch_id']}",cohort_seed=seed)
        return out

    generate86.batch=packet
