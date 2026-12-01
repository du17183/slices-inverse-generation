"""C2-derived numeric candidates. Gold identity is only a checked label."""
from prefix_graph import PrefixGraph


def legal_endpoints(prefix: PrefixGraph, remaining: int):
    if prefix.unaddressable or remaining<=0 or prefix.phase not in ("atoms","edge","second"):
        return ()
    allowed=prefix.lex.allowed(remaining,2)
    return tuple(sorted(prefix.g.indices[token] for token in allowed if token in prefix.g.indices))


def mask_bits(values):
    return sum(1<<i for i in values)
