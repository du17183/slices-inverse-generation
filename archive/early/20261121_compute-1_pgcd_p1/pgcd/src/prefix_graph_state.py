"""Incremental exact-voltage graph and Strategy 4 prefix state for MatterGPT."""
from fractions import Fraction

from periodic_graph_validator import ELEMENTS, LABELS, ZERO, edge_key
from slices.utils_wyckoff import get_tokenized_enc


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


class VoltageGraph:
    """Store p(node)-p(parent). Directed edge (u,v,t) enforces p(v)-p(u)=t."""

    def __init__(self):
        self.parents = []
        self.size = []
        self.offset = []
        self.components = 0
        self.used = set()
        self.keys = set()
        self.basis = {}
        self.cycles = []

    def atom(self):
        self.parents.append(len(self.parents))
        self.size.append(1)
        self.offset.append(ZERO)
        self.components += 1

    def locate(self, u):
        total = ZERO
        while u != self.parents[u]:
            total = add(total, self.offset[u])
            u = self.parents[u]
        return u, total

    @property
    def rank(self):
        return len(self.basis)

    def reduce(self, v):
        row = list(map(Fraction, v))
        for pivot, basis in sorted(self.basis.items()):
            if row[pivot]:
                coefficient = row[pivot]
                row = [x - coefficient * y for x, y in zip(row, basis, strict=True)]
        return row

    def delta(self, u, v, t):
        a, pu = self.locate(u)
        b, pv = self.locate(v)
        return a, b, sub(add(pu, t), pv)

    def edge(self, u, v, t):
        a, b, change = self.delta(u, v, t)
        self.used.update((u, v))
        self.keys.add(edge_key(u, v, t))
        if a == b:
            if change != ZERO:
                self.cycles.append(change)
            if self.rank < 3 and change != ZERO:
                row = self.reduce(change)
                pivot = next((i for i, x in enumerate(row) if x), None)
                if pivot is not None:
                    base = row[pivot]
                    self.basis[pivot] = [x / base for x in row]
        else:
            if self.size[a] < self.size[b]:
                self.parents[a] = b
                self.offset[a] = tuple(-x for x in change)
                self.size[b] += self.size[a]
            else:
                self.parents[b] = a
                self.offset[b] = change
                self.size[a] += self.size[b]
            self.components -= 1

    def lower_bound(self, rank, connected, edge=None):
        """Optimistic additional edge count for each requested graph condition."""
        used = len(self.used)
        components, current_rank = self.components, self.rank
        if edge is not None:
            u, v, t = edge
            a, b, change = self.delta(u, v, t)
            used += len({u, v} - self.used)
            if a != b:
                components -= 1
            elif current_rank < rank and any(self.reduce(change)):
                current_rank += 1
        cover = (len(self.parents) - used + 1) // 2
        join = components - 1 if connected else 0
        return max(cover, join + max(0, rank - current_rank))


class TokenGrammar:
    def __init__(self, vocab):
        self.indices = {k: int(k) for k in vocab if k.isascii() and k.isdecimal()}
        self.translations = LABELS.keys() & vocab
        self.elements = ELEMENTS & vocab
        self.header_ends = {()}
        self.header_next = {}
        for sg in range(1, 231):
            header = tuple(get_tokenized_enc(sg).split())
            if any(k not in vocab or k in ELEMENTS for k in header):
                continue
            self.header_ends.add(header)
            for i, word in enumerate(header):
                self.header_next.setdefault(header[:i], set()).add(word)


class PrefixState:
    def __init__(self, grammar, level, rank_goal=0, connect=False):
        self.grammar = grammar
        self.level = level
        self.rank_goal = rank_goal if level >= 4 else 0
        self.connect = bool(connect and level >= 5)
        self.graph = VoltageGraph()
        self.header = ()
        self.phase = "header"
        self.nodes = []
        self.edges = []
        self.a = self.b = None
        self.ended = False

    def complete(self):
        if self.phase != "end_or_edge" or not self.edges:
            return False
        if self.level >= 2 and len(self.graph.used) != len(self.nodes):
            return False
        return self.graph.rank >= self.rank_goal and (not self.connect or self.graph.components == 1)

    def allowed(self, remaining):
        grammatical = self.grammar
        nodes = {k for k, i in grammatical.indices.items() if i < len(self.nodes)}
        if self.ended:
            return {"<"}
        if self.phase == "header":
            values = set(grammatical.header_next.get(self.header, ()))
            if self.header in grammatical.header_ends and remaining >= 4:
                values |= grammatical.elements
            return values
        if self.phase in ("atoms", "end_or_edge"):
            values = {"<"} if self.complete() else set()
            if remaining >= 4 and self.phase == "atoms":
                values |= grammatical.elements
            lower = self.graph.lower_bound(self.rank_goal, self.connect) if self.level >= 5 else 0
            if remaining >= 3 and lower <= remaining // 3:
                values |= nodes
            return values
        if self.phase == "endpoint":
            return nodes if remaining >= 2 else set()
        if self.phase == "translation":
            if remaining < 1:
                return set()
            values = set()
            for token in grammatical.translations:
                shift = LABELS[token]
                if self.level >= 3 and edge_key(self.a, self.b, shift) in self.graph.keys:
                    continue
                if self.level >= 5 and self.graph.lower_bound(self.rank_goal, self.connect, (self.a, self.b, shift)) > (remaining - 1) // 3:
                    continue
                values.add(token)
            return values
        raise AssertionError(self.phase)

    def append(self, token):
        if self.ended:
            if token != "<":
                raise ValueError("nonpadding token after terminal")
            return
        if token == "<":
            self.ended = True
        elif self.phase == "header" and token not in self.grammar.elements:
            self.header += (token,)
        elif self.phase in ("header", "atoms") and token in self.grammar.elements:
            self.nodes.append(token)
            self.graph.atom()
            self.phase = "atoms"
        elif self.phase in ("atoms", "end_or_edge"):
            self.a = self.grammar.indices[token]
            self.phase = "endpoint"
        elif self.phase == "endpoint":
            self.b = self.grammar.indices[token]
            self.phase = "translation"
        elif self.phase == "translation":
            shift = LABELS[token]
            self.graph.edge(self.a, self.b, shift)
            self.edges.append((self.a, self.b, shift))
            self.phase = "end_or_edge"
        else:
            raise ValueError(f"unrecognized phase {self.phase}")
