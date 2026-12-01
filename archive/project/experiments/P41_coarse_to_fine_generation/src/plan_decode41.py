"""M0: an optional score-only observer of the immutable C2 legal set."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True, slots=True)
class Plan:
    nodes: float
    density: float

    def __post_init__(self):
        if not (math.isfinite(self.nodes) and 1 <= self.nodes <= 20):
            raise ValueError("Plan nodes outside decoder window")
        if not (math.isfinite(self.density) and self.density > 0):
            raise ValueError("Invalid density")


@dataclass(frozen=True, slots=True)
class Committed:
    edges: int = 0

    def after(self, prefix, token):
        """Call before the unmodified C2 append; no look-ahead or mutation."""
        if prefix.phase == "image" and token in prefix.g.labels:
            return Committed(self.edges + 1)
        return self


def residual(n, edges, plan):
    return abs(n - plan.nodes) / plan.nodes + .25 * abs(edges / max(1, n) - plan.density) / max(1., plan.density)


def shifts(prefix, committed, legal, plan, strength=.75):
    """Returns exactly one shift per supplied legal index, with the original ordering."""
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Invalid strength")
    out = np.zeros(len(legal), dtype=np.float64)
    if strength == 0 or plan is None or not len(legal):
        return out
    n, e = prefix.n, committed.edges
    phase = prefix.phase
    old = residual(n, e, plan)
    grammar = prefix.g
    allowed = set(legal)
    if (phase == "header" and prefix.header in grammar.headers) or phase == "atoms":
        atom_delta = residual(n + 1, e, plan) - old
        out[:] = np.array([int(grammar.itos[v] in grammar.elements) for v in legal]) * (-strength * atom_delta)
    elif phase == "image":
        # Every valid v at this phase commits one complete raw edge.
        out[:] = -strength * (residual(n, e + 1, plan) - old)
    elif phase == "edge" and grammar.stoi["<"] in allowed:
        if not prefix.ready(2):
            raise AssertionError("EOS present outside the immutable C2 contract")
        # EOS is a committed terminal event. A shortfall decreases its score.
        i = tuple(legal).index(grammar.stoi["<"])
        out[i] = -strength * .25 * (plan.density - e / max(1,n)) / max(1.,plan.density)
    return out


def apply(logits, prefix, committed, legal, plan, strength=.75):
    """Does not modify the logits array, prefix state, legal ids, or RNG."""
    if strength == 0 or plan is None or not len(legal):
        return logits
    delta = shifts(prefix, committed, legal, plan, strength)
    if not np.any(delta):
        return logits
    result = np.array(logits, copy=True)
    ix = np.asarray(legal,dtype=int)
    if result.ndim != 1 or np.any((ix < 0) | (ix >= len(result))) or not np.isfinite(result[ix]).all():
        raise ValueError("Invalid normal frozen output")
    # Centering removes common shifts, e.g. all image labels committing one edge.
    # It is exactly probability-preserving before the correction.
    delta = delta - delta[0]
    if not np.any(delta):
        return logits
    result[ix] += delta
    return result
