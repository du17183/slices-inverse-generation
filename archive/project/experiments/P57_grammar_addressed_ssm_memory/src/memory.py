"""Request-local memory and adapter preserving P56's parameters and retrieval timing."""
from dataclasses import dataclass

import torch

from attachment import Attached
from recurrence import make_backend, projection


@dataclass(frozen=True)
class Declaration:
    node_id: int
    position: int
    element: str
    version: int


@dataclass(frozen=True)
class Event:
    role: str
    position: int
    declared: int
    write: int = -1
    query: int = -1
    element: str = ""


class NodeMemory:
    def __init__(self, like, width=128, slots=20):
        self.bank = like.new_zeros(slots, width)
        self.metadata = [None] * slots
        self.version = 0

    def write(self, node_id, hidden_state, position, element):
        if not (0 <= node_id < len(self.metadata)) or self.metadata[node_id] is not None:
            raise ValueError("Slot is outside the declared address domain or was already written")
        if hidden_state.shape != self.bank[node_id].shape:
            raise ValueError("Wrong hidden shape")
        self.bank[node_id].copy_(hidden_state)
        self.version += 1
        self.metadata[node_id] = Declaration(node_id, position, element, self.version)

    def read(self, node_ids, before=None):
        safe = [i if 0 <= i < len(self.metadata) else 0 for i in node_ids]
        good = [0 <= i < len(self.metadata) and self.metadata[i] is not None
                and (before is None or self.metadata[i].position < before) for i in node_ids]
        ix = torch.as_tensor(safe, device=self.bank.device, dtype=torch.long)
        valid = torch.as_tensor(good, device=self.bank.device, dtype=torch.bool)
        got = self.bank.index_select(0, ix)
        return torch.where(valid[:, None], got, 0.), valid

    def clone(self):
        other = object.__new__(type(self))
        other.bank = self.bank.clone()
        other.metadata = self.metadata.copy()
        other.version = self.version
        return other

    def snapshot(self):
        return self.clone()

    def restore(self, snapshot):
        if self.bank.shape != snapshot.bank.shape:
            raise ValueError("Memory capacity mismatch")
        self.bank.copy_(snapshot.bank)
        self.metadata = snapshot.metadata.copy()
        self.version = snapshot.version

    def reset(self):
        self.bank.zero_()
        self.metadata[:] = [None] * len(self.metadata)
        self.version = 0

    @classmethod
    def from_prefix(cls, z, events, slots):
        memory = cls(z, z.shape[-1], slots)
        for event in events:
            if event.write >= 0:
                memory.write(event.write, z[event.position], event.position, event.element)
        return memory


class Adapter(Attached):
    def __init__(self, backend="torch", quantize=False):
        super().__init__()
        self.backend = make_backend(backend)
        self.quantize = quantize
        self.core.gate.requires_grad_(False)  # P56 fixes this inner gate to 1.
        self.core.gate.fill_(1.)

    def initial(self, hidden):
        return hidden.new_zeros((1, self.core.h, self.core.p, self.core.n), dtype=torch.float32)

    def core_sequence(self, hidden, state):
        x, loga, dt, b, c = projection(self.core, hidden, self.quantize)
        y, state = self.backend(x, loga, dt, b, c, state)
        return y.flatten(-2), state

    def combine(self, hidden, ssm, retrieved, operational=True):
        value = self.core.read(retrieved)
        if not operational:
            value = torch.zeros_like(value)
        fused = self.core.out(torch.cat((ssm, value), dim=-1))
        return self.up(self.core.base(hidden + fused))

    def complete(self, hidden, events, slots=20, mode="complete"):
        z = self.dn(hidden)
        y, ssm = self.core_sequence(z[None], self.initial(hidden))
        memory = NodeMemory.from_prefix(z, events, slots)
        # Each event's address was derived before its predicted token existed.
        queries = [e.query if e.query >= 0 and memory.metadata[e.query] is not None
                   and memory.metadata[e.query].position < e.position else -1 for e in events]
        retrieved, valid = memory.read(queries)
        update = self.combine(z, y[0], retrieved, mode in ("complete", "retrieval"))
        return update, ssm, memory, retrieved, valid, y[0]

    def incremental(self, hidden, event, ssm, memory, mode="complete"):
        z = self.dn(hidden[None])[0]
        y, next_ssm = self.core_sequence(z[None, None], ssm)
        # For hot non-retrieval positions, skip gathers and host-device metadata work.
        eligible = mode in ("complete", "retrieval") and event.query >= 0
        if eligible:
            got = memory.read([event.query], before=event.position)[0][0]
        else:
            got = torch.zeros_like(z)
        if mode == "ssm":
            return None, next_ssm, got
        if mode != "retrieval" and event.write >= 0:
            memory.write(event.write, z, event.position, event.element)
        delta = self.combine(z[None], y[0], got[None], True)[0]
        return delta, next_ssm, got
