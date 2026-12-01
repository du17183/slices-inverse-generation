"""Causal graph snapshots with element, orientation, voltage and multiplicity."""
from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from math import sqrt
from event43 import G,BOS,EOS,read_events
from mask30 import Masks,Prefix
from constraints import State
from policies import allowed


def marker(x):
    return blake2b(repr(x).encode(),digest_size=16).hexdigest()


@dataclass(frozen=True)
class Partial:
    elements:tuple
    edges:tuple

    def add(self,u,v,image):
        n=len(self.elements)
        if not (0<=u<n and 0<=v<n and len(image)==3):
            raise ValueError('Invalid periodic edge')
        return Partial(self.elements, (*self.edges,(u,v,tuple(image))))

    def reindex(self,order):
        inverse={j:k for k,j in enumerate(order)}
        if set(inverse)!=set(range(len(self.elements))):
            raise ValueError('Not a permutation')
        return Partial(tuple(self.elements[j] for j in order),
                       tuple((inverse[u],inverse[v],t) for u,v,t in self.edges))

    def feature(self):
        friends=[[] for _ in self.elements]
        tags=Counter({(0,x):n for x,n in Counter(self.elements).items()})
        for i,j,t in self.edges:
            rev=tuple(-q for q in t)
            friends[i].append((j,t));friends[j].append((i,rev))
            sig=min((self.elements[i],self.elements[j],t),(self.elements[j],self.elements[i],rev))
            tags[(1,sig,i==j)]+=1
        labels=list(self.elements)
        for i in range(2):
            labels=[marker((labels[k],tuple(sorted((t,labels[j]) for j,t in v))))
                    for k,v in enumerate(friends)]
            tags.update({(i+2,x):n for x,n in Counter(labels).items()})
        tags.update({(4,x):n for x,n in Counter(len(v) for v in friends).items()})
        return {marker(k):v for k,v in tags.items()}


def similarity(a,b):
    if not a or not b:
        raise ValueError('Empty feature set')
    z=sum(v*b.get(k,0) for k,v in a.items())
    return z/sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))


def decode_graph(ids):
    ev=read_events(ids)
    elements=tuple(row[5][1] for row in ev if row[1]=='NODE')
    edges=tuple((r[5][0],r[5][1],tuple(r[5][3])) for r in ev if r[1]=='EDGE')
    if not elements or not edges:
        raise ValueError('No complete graph edge')
    return Partial(elements,edges)


def cut(g,n):
    if not 0<n<=len(g.edges):
        raise ValueError('Snapshot outside committed edges')
    return Partial(g.elements,g.edges[:n])


def legality(ids,masks):
    plain=State(G)
    inc=Prefix(G)
    for j,t in enumerate(ids[1:]):
        if j>=415:raise ValueError('Exceeded locked SLICES budget')
        valid=allowed(plain,415-j,'C2')
        a=None if valid is None else {G.stoi[w] for w in valid}
        z=masks.allowed_ids(inc,415-j)
        b=None if z is None else set(z)
        if a!=b or (b is not None and t not in b):
            raise ValueError((j,t,a,b))
        yield j,plain.phase,z
        plain.append(G.itos[t])
        inc.append(G.itos[t])


def event_scores(logp_u,logp_v,label_logp,legal_labels,penalties,strength):
    """Exact log p(u,v,d|prefix,c), restricted to the fixed U,V conditional slice."""
    import numpy as np
    used=np.asarray(legal_labels,dtype=int)
    if len(set(used))!=len(used) or not np.isfinite([logp_u,logp_v]).all():
        raise ValueError('Invalid conditional event')
    raw=float(logp_u)+float(logp_v)+np.asarray(label_logp)[used]
    if len(used)!=len(penalties) or not np.isfinite(raw).all() or not np.isfinite(penalties).all():
        raise ValueError('Incomplete label log probabilities')
    if any(not 0<=q<=1 for q in penalties):
        raise ValueError('Invalid penalty')
    return raw,raw-strength*np.asarray(penalties)
