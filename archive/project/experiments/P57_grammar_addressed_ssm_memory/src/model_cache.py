"""Fixed checkpoint backbone, with a position-preserving KV adapter outside upstream source."""
from copy import copy
from dataclasses import dataclass, replace

import torch
from torch.nn.functional import pad, scaled_dot_product_attention

from constraints import Grammar
from io27 import BOS, EOS, STOI, VOCAB, WINDOW
from mask30 import Masks, Prefix
from model27 import MatterGPT, MatterGPTConfig, SETTINGS, read_weight
from data45 import START, START_SHA
from attachment import digest

from memory import Event, NodeMemory


IGNORE = Event("BOS", 0, 0)


def load_model(device="cpu"):
    if digest(START) != START_SHA:
        raise ValueError("Frozen MatterGPT weights changed")
    # The pinned checkpoint has separate q/k/v parameters, not flash_attn qkv.
    model = MatterGPT(MatterGPTConfig(**SETTINGS, use_flash_attn=False))
    model.load_state_dict(read_weight(START), strict=True)
    return model.eval().requires_grad_(False).to(device)


def clone_parser(state):
    new = copy(state)
    new.covered = state.covered.copy()
    new.words = state.words.copy()
    new.keys = state.keys.copy()
    return new


class GrammarTrack:
    def __init__(self, grammar=None):
        self.grammar = Grammar(STOI) if grammar is None else grammar
        self.masks = Masks(self.grammar)
        self.slots = len(self.grammar.indices)

    def allowed(self, state, position):
        return self.masks.allowed_ids(state, WINDOW - position + 1)

    def event(self, state, token, position, strict=True):
        if position >= WINDOW:
            raise ValueError("MatterGPT context exhausted")
        if position == 0:
            if token != BOS:
                raise ValueError("Missing BOS")
            return IGNORE
        if not (0 <= token < len(VOCAB)) or token == BOS:
            raise ValueError("Invalid token")
        old_phase, old_n = state.phase, state.n
        if strict and (old_phase == "ended" or token not in self.allowed(state, position)):
            raise ValueError(f"Invalid C2 token at {position}, phase {old_phase}")
        word = VOCAB[token]
        state.append(word)
        write = old_n if state.phase == "atoms" and state.n == old_n + 1 and old_n < self.slots else -1
        read = state.u if old_phase in ("atoms", "edge") and state.phase == "second" and state.u < self.slots else -1
        if write >= 0:
            role = "NODE"
        elif read >= 0:
            role = "U"
        elif old_phase == "second" and state.phase == "image":
            role = "V"
        elif old_phase == "image" and state.phase == "edge":
            role = "PERIOD"
        elif token == EOS:
            role = "EOS"
        else:
            role = old_phase
        return Event(role, position, state.n, write, read, word if write >= 0 else "")

    def parse(self, tokens, strict=True):
        state = Prefix(self.grammar)
        events = [self.event(state, token, pos, strict) for pos, token in enumerate(tokens)]
        return state, events


def qkv(attention, hidden):
    def reshape(result):
        b, t, d = result.shape
        return result.reshape(b, t, attention.n_head, d // attention.n_head).transpose(1, 2)
    return reshape(attention.query(hidden)), reshape(attention.key(hidden)), reshape(attention.value(hidden))


def apply_attention(attention, q, k, v, causal, mask=None):
    b, heads, t, d = q.shape
    value = scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0., is_causal=causal)
    return attention.resid_drop(attention.proj(value.transpose(1, 2).contiguous().view(b, t, heads*d)))


def embed(model, x, position):
    return model.drop(model.tok_emb(x) + model.pos_emb[:, position:position + x.shape[1]] +
                      model.type_emb(torch.ones_like(x)))


def conditioned_ragged_step(model, tokens, positions, caches):
    # Batch one position per request, with mask for all artificial KV padding.
    index = torch.as_tensor(positions, device=tokens.device)
    h = model.tok_emb(tokens) + model.pos_emb[:, index].transpose(0, 1) + model.type_emb(torch.ones_like(tokens))
    source = model.drop(h)
    outputs = []
    updated = [[] for _ in positions]
    widths = [p+2 for p in positions]  # condition, BOS and tokens already consumed
    longest = max(widths)
    right = torch.arange(longest, device=tokens.device)[None, :] < torch.as_tensor(widths, device=tokens.device)[:, None]
    offset = 0
    for stream in (model.blocks_1, model.blocks_2):
        hidden = source
        for layer in stream:
            q, k, v = qkv(layer.attn, layer.ln1(hidden))
            pairs = [(torch.cat((old[offset][0],k[i:i+1]),2),torch.cat((old[offset][1],v[i:i+1]),2))
                     for i,old in enumerate(caches)]
            assert all(pair[0].shape[2] == w for pair,w in zip(pairs,widths,strict=True))
            full_key = torch.cat([pad(pair[0],(0,0,0,longest-w)) for pair,w in zip(pairs,widths,strict=True)])
            full_val = torch.cat([pad(pair[1],(0,0,0,longest-w)) for pair,w in zip(pairs,widths,strict=True)])
            for single,pair in zip(updated,pairs,strict=True):
                single.append(pair)
            hidden = hidden + apply_attention(layer.attn,q,full_key,full_val,False,right[:,None,None,:])
            hidden = hidden + layer.mlp(layer.ln2(hidden))
            offset += 1
        outputs.append(hidden)
    return model.linear(torch.cat(outputs,-1)), [tuple(v) for v in updated]


def readout(model, h):
    return model.head(model.ln_f(h))


def conditioned_prefix(model, ids, prop, sym):
    data = embed(model, ids, 0)
    shape = (ids.shape[0], 1)
    types = torch.zeros(shape, dtype=torch.long, device=ids.device)
    a = torch.cat((model.prop_nn(prop[:, None]) + model.type_emb(types), data), 1)
    b = torch.cat((model.sym_nn(sym)[:, None] + model.type_emb(types + 2), data), 1)
    caches = []
    streams = []
    for value, stream in ((a, model.blocks_1), (b, model.blocks_2)):
        for layer in stream:
            q, k, v = qkv(layer.attn, layer.ln1(value))
            value = value + apply_attention(layer.attn, q, k, v, True)
            value = value + layer.mlp(layer.ln2(value))
            caches.append((k.contiguous(), v.contiguous()))
        streams.append(value[:, 1:])
    return model.linear(torch.cat(streams, dim=-1)), tuple(caches)


def conditioned_step(model, token, position, caches):
    source = embed(model, token, position)
    output = []
    updated = []
    offset = 0
    for stream in (model.blocks_1, model.blocks_2):
        hidden = source
        for layer in stream:
            q, k, v = qkv(layer.attn, layer.ln1(hidden))
            old_key, old_value = caches[offset]
            full_key = torch.cat((old_key, k), dim=2)
            full_value = torch.cat((old_value, v), dim=2)
            hidden = hidden + apply_attention(layer.attn, q, full_key, full_value, False)
            hidden = hidden + layer.mlp(layer.ln2(hidden))
            updated.append((full_key, full_value))
            offset += 1
        output.append(hidden)
    return model.linear(torch.cat(output, dim=-1)), tuple(updated)


@dataclass(frozen=True)
class Checkpoint:
    request: str
    generation: int
    prop: torch.Tensor
    sym: torch.Tensor
    tokens: tuple
    parser: Prefix
    cache: tuple
    ssm: torch.Tensor | None
    memory: NodeMemory | None
    logits: torch.Tensor
    last_hidden: torch.Tensor
    last_retrieved: torch.Tensor | None
    eos: bool

    def deep_copy(self):
        return replace(
            self, prop=self.prop.clone(), sym=self.sym.clone(), parser=clone_parser(self.parser),
            cache=tuple(tuple(x.clone() for x in layer) for layer in self.cache),
            ssm=None if self.ssm is None else self.ssm.clone(),
            memory=None if self.memory is None else self.memory.clone(),
            logits=self.logits.clone(), last_hidden=self.last_hidden.clone(),
            last_retrieved=None if self.last_retrieved is None else self.last_retrieved.clone(),
        )


class Engine:
    def __init__(self, model, adapter, tracker, enabled=True):
        self.model, self.adapter, self.tracker = model, adapter, tracker
        self.enabled = enabled

    @property
    def device(self):
        return self.model.pos_emb.device

    def tokens(self, tokens):
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def forward(self, ids, prop, sym, events=None):
        if not self.enabled:
            # The disabled native full-prefix path registers no hook.
            return self.model(ids, prop=prop, sym=sym)[0]
        if ids.shape[0] != 1 or events is None:
            raise ValueError("One causal event trace per prefix")
        def intervene(_, args, output):
            update, *_ = self.adapter.complete(output[0, 1:], events, self.tracker.slots)
            return torch.cat((output[:, :1], output[:, 1:] + self.adapter.alpha * update[None]), 1)
        handle = self.model.linear.register_forward_hook(intervene)
        try:
            return self.model(ids, prop=prop, sym=sym)[0]
        finally:
            handle.remove()

    def prefill(self, request, ids, prop, sym, generation=0, strict=True):
        if not ids:
            raise ValueError("Empty prefix")
        state, events = self.tracker.parse(ids, strict)
        h, kv = conditioned_prefix(self.model, self.tokens(ids), prop, sym)
        ssm = memory = last = None
        if self.enabled:
            delta, ssm, memory, got, _, _ = self.adapter.complete(h[0], events, self.tracker.slots)
            h = h + self.adapter.alpha * delta[None]
            last = got[-1]
        logits = readout(self.model, h)
        ready = Checkpoint(request, generation, prop, sym, tuple(ids), state, kv, ssm, memory,
                           logits[:, -1], h[:, -1], last, state.phase == "ended")
        return ready, logits, events

    def step(self, current, token):
        planner = clone_parser(current.parser)
        position = len(current.tokens)
        event = self.tracker.event(planner, token, position)
        h, kv = conditioned_step(self.model, self.tokens([token]), position, current.cache)
        ssm = memory = got = None
        if self.enabled:
            memory = current.memory.clone() if event.write >= 0 else current.memory
            delta, ssm, got = self.adapter.incremental(h[0, 0], event, current.ssm, memory)
            h = h + self.adapter.alpha * delta[None, None]
        logits = readout(self.model, h)[:, -1]
        return replace(current, tokens=(*current.tokens, token), parser=planner, cache=kv, ssm=ssm, memory=memory,
                       logits=logits, last_hidden=h[:, -1], last_retrieved=got, eos=planner.phase == "ended"), event

    def step_batch(self, requests, token_ids):
        if len({(r.request, r.generation) for r in requests}) != len(requests):
            raise ValueError("Duplicate request identity in a batch")
        if not requests or len(requests) != len(token_ids):
            raise ValueError("Each live request needs exactly one token")
        parsers = [clone_parser(r.parser) for r in requests]
        positions = [len(r.tokens) for r in requests]
        events = [self.tracker.event(p,t,i) for p,t,i in zip(parsers,token_ids,positions,strict=True)]
        ids = torch.tensor(token_ids,dtype=torch.long,device=self.device)[:,None]
        h, kv = conditioned_ragged_step(self.model,ids,positions,[r.cache for r in requests])
        outputs = []
        for i,(r,token,parser,event,keyvalues) in enumerate(zip(requests,token_ids,parsers,events,kv,strict=True)):
            state = memory = got = None
            hidden = h[i:i+1]
            if self.enabled:
                memory = r.memory.clone() if event.write >= 0 else r.memory
                delta,state,got = self.adapter.incremental(hidden[0,0],event,r.ssm,memory)
                hidden = hidden + self.adapter.alpha * delta[None,None]
            current = replace(r,tokens=(*r.tokens,token),parser=parser,cache=keyvalues,ssm=state,memory=memory,
                              logits=readout(self.model,hidden)[:,-1],last_hidden=hidden[:,-1],last_retrieved=got,
                              eos=parser.phase == "ended")
            outputs.append((current,event))
        return outputs

    @staticmethod
    def snapshot(current):
        return current.deep_copy()

    @staticmethod
    def restore(current, snapshot):
        if (current.request, current.generation) != (snapshot.request, snapshot.generation):
            raise ValueError("Snapshot belongs to another request or generation")
        return snapshot.deep_copy()

    @staticmethod
    def reset(current):
        # Release references including KV, SSM and memory. A new request uses a fresh generation.
        return current.request, current.generation + 1
