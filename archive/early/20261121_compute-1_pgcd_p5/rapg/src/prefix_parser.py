"""Strategy 4 grammar and the P2 rank-agnostic terminal acceptance contract."""
from functools import lru_cache

import numpy as np
from slices.core import SLICES
from periodic_graph_validator import ELEMENTS, LABELS
from prefix_graph_state import TokenGrammar

from prefix_state import PrefixState, edge_key, axis_pattern


class Grammar(TokenGrammar):
    def __init__(self, vocab):
        vocab = set(vocab)
        super().__init__(vocab)
        self.index_words = {i: word for word, i in self.indices.items()}
        self.labels = {w: LABELS[w] for w in self.translations}
        self.pattern = {w: axis_pattern(t) for w,t in self.labels.items()}
        self.self_capacity = len({edge_key(0, 0, t) for t in self.labels.values()})
        self.label_patterns = set(self.pattern.values())
        self.header_distance = {}
        for end in self.header_ends:
            for i in range(len(end)+1):
                prefix = end[:i]
                d = len(end)-i
                self.header_distance[prefix] = min(self.header_distance.get(prefix,d),d)
        self.first_missing_index = next(i for i in range(len(self.indices)+1) if i not in self.index_words)


class Terminator:
    """Match the shared B1–B3 endpoint plus pinned native check; isolate NumPy RNG."""
    def __init__(self):
        self.parser = SLICES(relax_model="none")

    @lru_cache(maxsize=4096)
    def native(self, text):
        rng = np.random.get_state()
        try:
            np.random.seed(2601121)
            return bool(self.parser.check_SLICES(text, strategy=4, dupli_check=True))
        finally:
            np.random.set_state(rng)

    def accepts(self, state):
        return (state.phase == "edge" and len(state.covered) == len(state.nodes)
                and self.native(" ".join(state.words)))


class Parser:
    def __init__(self, grammar, terminator, horizon=415):
        if not 1 <= horizon <= 415:
            raise ValueError("shared horizon must be in 1..415")
        self.grammar = grammar
        self.terminator = terminator
        self.state = PrefixState(horizon)

    def content_candidates(self):
        s,g = self.state,self.grammar
        r = s.remaining
        q = s.phase
        if r <= 0 or q == "closed":
            return set()
        if q == "header":
            candidates = set(g.header_next.get(s.header, ()))
            if r >= 4 and s.header in g.header_ends:
                candidates.update(g.elements)
            return candidates
        ids = {w for w,i in g.indices.items() if i < len(s.nodes)}
        if q in ("atoms","edge"):
            result = set(ids) if r >= 3 else set()
            if q == "atoms" and r >= 4:
                result.update(g.elements)
            return result
        if q == "second":
            return ids if r >= 2 else set()
        return {w for w,t in g.labels.items() if edge_key(s.u,s.v,t) not in s.keys}

    def can_finish(self):
        return self.terminator.accepts(self.state)

    def append(self, token, *, known_legal=False):
        s,g = self.state,self.grammar
        if s.remaining <= 0 or s.phase=="closed":
            raise ValueError("closed or budget-exhausted prefix")
        if token == "<":
            if not self.can_finish():
                raise ValueError("premature EOS")
            s.phase = "closed"
        elif not known_legal and token not in self.content_candidates():
            raise ValueError(f"illegal token {token!r} in phase {s.phase}")
        elif s.phase=="header" and token not in g.elements:
            s.header += (token,)
        elif s.phase in ("header","atoms") and token in g.elements:
            s.add_node(token); s.phase="atoms"
        elif s.phase in ("atoms","edge"):
            s.u=g.indices[token]; s.phase="second"
        elif s.phase=="second":
            s.v=g.indices[token]; s.phase="label"
        else:
            s.add_edge(g.labels[token]); s.phase="edge"
        s.words.append(token)
