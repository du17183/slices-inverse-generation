"""Prefix-only grammar and audited integer graph state for SLICES-PLUS."""
from collections import defaultdict
from dataclasses import dataclass, field

from slices.utils_wyckoff import get_tokenized_enc

from periodic_graph_validator import ELEMENTS,LABELS,ZERO,edge_key,graph_state


class TokenSchema:
    def __init__(self,vocab):
        self.tokens=set(vocab)
        self.elements=sorted(self.tokens & ELEMENTS)
        self.indices={int(x):x for x in self.tokens if x.isascii() and x.isdecimal() and str(int(x))==x}
        self.translations={x:y for x,y in LABELS.items() if x in self.tokens}
        self.next_prefix=defaultdict(set)
        self.complete_prefix={()}
        for sg in range(1,231):
            prefix=tuple(get_tokenized_enc(sg).split())
            if not all(x in self.tokens and x not in ELEMENTS for x in prefix):
                continue
            self.complete_prefix.add(prefix)
            for i,x in enumerate(prefix):
                self.next_prefix[prefix[:i]].add(x)
        if not self.elements or 0 not in self.indices or not self.translations or "<" not in self.tokens:
            raise ValueError("incomplete frozen token schema")


@dataclass
class PrefixState:
    schema: TokenSchema
    phase: str = "prefix"
    prefix: tuple = ()
    node_types: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    edge_keys: set = field(default_factory=set)
    used_nodes: set = field(default_factory=set)
    used_tokens: int = 0
    i: int | None = None
    j: int | None = None
    terminal_cache: bool | None = None
    periodic_rank: int = 0
    remaining_budget: int = 0

    def terminal_ready(self):
        if self.phase!="edge_start" or not self.edges or len(self.used_nodes)!=len(self.node_types):
            return False
        if self.terminal_cache is None:
            info=graph_state(self.node_types,self.edges)
            self.periodic_rank=info["periodic_rank"]
            self.terminal_cache=(info["components"]==1 and info["lattice_index"]==1)
        return self.terminal_cache

    def possible_labels(self,i,j):
        return (s for s,v in self.schema.translations.items() if not (i==j and v==ZERO)
                and edge_key(i,j,v) not in self.edge_keys)

    def possible_second_indices(self,i):
        return {x for j,x in self.schema.indices.items()
                if j<len(self.node_types) and next(self.possible_labels(i,j),None) is not None}

    def possible_first_indices(self):
        return {x for i,x in self.schema.indices.items()
                if i<len(self.node_types) and self.possible_second_indices(i)}

    def allowed(self,remaining):
        self.remaining_budget=remaining
        schema=self.schema
        if self.phase in ("ended","dead"):
            return {"<"}
        if self.phase=="prefix":
            starts=schema.next_prefix[self.prefix].copy()
            if self.prefix in schema.complete_prefix:
                starts.update(schema.elements if remaining>=4 else ())
            return starts
        if self.phase=="elements":
            can_add=remaining>=4 and len(self.node_types) in schema.indices
            result=set(schema.elements) if can_add else set()
            if remaining>=3:
                result.update(self.possible_first_indices())
            return result
        if self.phase=="edge_start":
            result=self.possible_first_indices() if remaining>=3 else set()
            if self.terminal_ready():
                result.add("<")
            return result
        if self.phase=="edge_end":
            return self.possible_second_indices(self.i) if remaining>=2 else set()
        if self.phase=="translation":
            return set(self.possible_labels(self.i,self.j))
        raise ValueError(self.phase)

    def accept(self,word):
        self.used_tokens+=1
        if self.phase in ("ended","dead"):
            return
        if self.phase=="prefix":
            if word in ELEMENTS:
                self.node_types.append(word)
                self.phase="elements"
            else:
                self.prefix+=word,
        elif self.phase=="elements":
            if word in ELEMENTS:
                self.node_types.append(word)
            else:
                self.i=int(word)
                self.phase="edge_end"
        elif self.phase=="edge_start":
            if word=="<":
                self.phase="ended"
            else:
                self.i=int(word)
                self.phase="edge_end"
        elif self.phase=="edge_end":
            self.j=int(word)
            self.phase="translation"
        elif self.phase=="translation":
            v=self.schema.translations[word]
            self.edges.append((self.i,self.j,v))
            self.edge_keys.add(edge_key(self.i,self.j,v))
            self.used_nodes.update((self.i,self.j))
            self.terminal_cache=None
            self.periodic_rank=graph_state(self.node_types,self.edges,compute_index=False)["periodic_rank"]
            self.phase="edge_start"

    def result(self):
        if self.phase=="dead":
            return "RULE_DEAD_END"
        if self.phase=="ended":
            return "EOS"
        return "BUDGET_COMPLETE_GRAPH" if self.terminal_ready() else "BUDGET_INCOMPLETE"
