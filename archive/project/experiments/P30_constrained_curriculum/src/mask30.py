"""Exact index masks for the frozen C2 controller."""
from collections import OrderedDict, defaultdict
from constraints import State


def lower_bound(n):
    return 3 * ((max(0, n) + 1)//2)


class Masks:
    """Compute legal masks once per state and remaining-budget interval."""
    def __init__(self, grammar, capacity=8192):
        self.g = grammar
        self.atom_ids = tuple(grammar.stoi[w] for w in grammar.elements)
        self.edge_ids = tuple(grammar.stoi[w] for w in grammar.labels)
        self.index_ids = tuple(grammar.stoi[str(i)] for i in range(len(grammar.indices)))
        self.eos = grammar.stoi["<"]
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = self.misses = self.calls = 0
        self.saved_intervals = 0

    def keys(self, s):
        if s.phase=="header":
            return (s.phase,s.header)
        if s.phase in ("ended","unknown"):
            return (s.phase,)
        u = s.u if s.phase in ("second","image") else None
        v = s.v if s.phase=="image" else None
        return s.phase,s.n,s.coverage_bits,u,v

    def cutoffs(self, key):
        phase = key[0]
        g = self.g
        cuts = defaultdict(list)
        if phase=="header":
            h = key[1]
            if h in g.headers:
                cuts[4].extend(self.atom_ids)
            for w in g.header_children[h]:
                cuts[5+g.header_distance[h+w]].append(g.stoi[w])
        elif phase=="ended":
            cuts[0].append(self.eos)
        elif phase!="unknown":
            unused,n,bits,u,v = key
            missing = n-bits.bit_count()
            if phase=="atoms" and n<len(self.index_ids):
                cuts[1+lower_bound(missing+1)].extend(self.atom_ids)
            if phase in ("atoms","edge"):
                for i, token in enumerate(self.index_ids[:n]):
                    cuts[3+lower_bound(missing-int(not (bits>>i)&1)-1)].append(token)
                if phase=="edge" and not missing:
                    cuts[0].append(self.eos)
            elif phase=="second":
                for i, token in enumerate(self.index_ids[:n]):
                    new = (((1<<u)|(1<<i))&~bits).bit_count()
                    cuts[2+lower_bound(missing-new)].append(token)
            elif phase=="image":
                new = (((1<<u)|(1<<v))&~bits).bit_count()
                cuts[1+lower_bound(missing-new)].extend(self.edge_ids)
        return tuple((k,tuple(v)) for k,v in sorted(cuts.items()))

    def allowed_ids(self, s, remaining):
        self.calls += 1
        key = self.keys(s)
        last = getattr(s,"mask_interval",None)
        if last is not None and last[0]==key and last[1]<=remaining<last[2]:
            self.saved_intervals += 1
            return last[3]
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            cuts = self.cache[key]
        else:
            self.misses += 1
            cuts = self.cutoffs(key)
            if self.capacity:
                self.cache[key] = cuts
                if len(self.cache)>self.capacity:
                    self.cache.popitem(last=False)
        ids = []
        start = -1
        end = 10**9
        for lower,tokens in cuts:
            if remaining<lower:
                end = lower
                break
            ids.extend(tokens)
            start = lower
        out=tuple(ids)
        s.mask_interval = (key,start,end,out)
        return out


class Prefix(State):
    def __init__(self, g):
        super().__init__(g)
        self.coverage_bits=0
        self.mask_interval=None

    def append(self,w):
        phase=self.phase
        super().append(w)
        if phase=="image" and self.phase=="edge":
            self.coverage_bits |= (1<<self.u)|(1<<self.v)
