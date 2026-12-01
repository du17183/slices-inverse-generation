"""Mutable, incremental periodic-graph state, with no voltage-rank goal."""
from dataclasses import dataclass, field


def edge_key(u, v, t):
    reverse = (-t[0], -t[1], -t[2])
    return min((u, v, t), (v, u, reverse))


def axis_pattern(shift):
    return (int(shift[0] != 0) | (int(shift[1] != 0) << 1) |
            (int(shift[2] != 0) << 2))


@dataclass
class PrefixState:
    horizon: int
    phase: str = "header"
    header: tuple = ()
    words: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    covered: set = field(default_factory=set)
    edges: list = field(default_factory=list)
    keys: set = field(default_factory=set)
    pair_counts: dict = field(default_factory=dict)
    patterns: int = 0
    cycles: int = 0
    components: int = 0
    u: int | None = None
    v: int | None = None

    @property
    def remaining(self):
        return self.horizon - len(self.words)

    def find(self, i):
        while self.parents[i] >= 0:
            i = self.parents[i]
        return i

    def add_node(self, token):
        self.nodes.append(token)
        self.parents.append(-1)
        self.components += 1

    def add_edge(self, shift):
        u, v = self.u, self.v
        edge = edge_key(u, v, shift)
        self.edges.append((u, v, shift))
        self.keys.add(edge)
        pair = edge[:2]
        self.pair_counts[pair] = self.pair_counts.get(pair, 0) + 1
        self.covered.update((u, v))
        self.patterns |= 1 << axis_pattern(shift)
        a, b = self.find(u), self.find(v)
        if a == b:
            self.cycles += 1
        else:
            if self.parents[a] > self.parents[b]:
                a, b = b, a
            self.parents[a] += self.parents[b]
            self.parents[b] = a
            self.components -= 1
