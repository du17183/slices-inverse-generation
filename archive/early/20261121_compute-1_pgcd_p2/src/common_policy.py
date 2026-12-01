"""CPU-testable common endpoint and 2×2 prefix policies for PGCD P2."""
from dataclasses import dataclass
from typing import Callable

from periodic_graph_validator import LABELS
from prefix_graph_state import PrefixState


@dataclass(frozen=True)
class EndpointPolicy:
    minimum_rank: int
    native_check: Callable[[str], bool] | None = None

    def __post_init__(self):
        if self.minimum_rank not in (0, 1, 2, 3):
            raise ValueError("minimum_rank must be between 0 and 3")
        if self.minimum_rank == 0 and self.native_check is None:
            raise ValueError("a rank-agnostic endpoint requires the native checker")
        if self.native_check is not None and self.minimum_rank not in (0, 3):
            raise ValueError("use the native endpoint alone or with an explicit rank-3 gate")

    def accepts(self, prefix):
        if not prefix.state.complete():
            return False
        if prefix.state.graph.rank < self.minimum_rank:
            return False
        return self.native_check is None or self.native_check(" ".join(prefix.words))


FACTORS = {
    "A0": (False, False),
    "A1": (True, False),
    "A2": (False, True),
    "A3": (True, True),
}


class CommonPolicyPrefix:
    """Shared P0 B1–B3 content constraints, with independently selected budget checks."""

    def __init__(self, grammar, endpoint, arm, horizon=415):
        if horizon < 1 or horizon > 415:
            raise ValueError("invalid content or generation horizon")
        self.state = PrefixState(grammar, level=3)
        self.endpoint = endpoint
        self.coverage_reserve, self.rank_reserve = FACTORS[arm]
        self.horizon = horizon
        self.words = []

    def _budget(self, edge=None, extra_uncovered=0):
        graph = self.state.graph
        uncovered = len(graph.parents) - len(graph.used) + extra_uncovered
        rank = graph.rank
        if edge is not None:
            u, v, shift = edge
            uncovered -= len({u, v} - graph.used)
            if self.rank_reserve and rank < self.endpoint.minimum_rank:
                a, b, change = graph.delta(u, v, shift)
                rank += int(a == b and any(graph.reduce(change)))
        need_cover = (uncovered + 1) // 2 if self.coverage_reserve else 0
        need_rank = max(0, self.endpoint.minimum_rank - rank) if self.rank_reserve else 0
        return max(need_cover, need_rank)

    def allowed(self):
        remaining = self.horizon - len(self.words)
        if self.state.ended or remaining <= 0:
            return set()
        base = self.state.allowed(remaining)
        base.discard("<")
        phase = self.state.phase
        if phase in ("header", "atoms"):
            if self._budget(extra_uncovered=1) > (remaining - 1) // 3:
                base.difference_update(self.state.grammar.elements)
        if phase in ("atoms", "end_or_edge"):
            if self._budget() > remaining // 3:
                base.difference_update(self.state.grammar.indices)
        if phase == "translation":
            slots = (remaining - 1) // 3
            base = {word for word in base if self._budget(
                (self.state.a, self.state.b, LABELS[word])) <= slots}
        if self.endpoint.accepts(self):
            base.add("<")
        return base

    def append(self, word):
        """Commit one token already accepted by allowed(). Never pad a closed request."""
        if self.state.ended or len(self.words) >= self.horizon:
            raise ValueError("terminal request")
        self.state.append(word)
        self.words.append(word)

    def accepted_at_length_cap(self):
        return len(self.words) == self.horizon and not self.state.ended and self.endpoint.accepts(self)
