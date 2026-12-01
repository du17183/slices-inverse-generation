"""Frozen sampling transform and transactional SLICES state shared by q and p."""
from copy import copy
import time

import numpy as np
import torch
from mask30 import Masks,Prefix
from io33 import BOS,EOS,VOCAB,STOI,D,WINDOW,normalize


class Cursor(Prefix):
    def __init__(self,grammar):
        super().__init__(grammar)
        self.ids=[]
        self.elements_seen=[]

    def fork(self):
        s=copy(self)
        s.ids=self.ids.copy()
        s.elements_seen=self.elements_seen.copy()
        s.covered=self.covered.copy()
        s.keys=self.keys.copy()
        s.words=self.words.copy()
        return s

    def push(self,i):
        if not 0<=i<len(VOCAB) or self.phase in ("unknown","ended"):
            raise ValueError("Cannot extend a terminal/invalid cursor")
        before=self.n
        self.append(VOCAB[i])
        if self.phase=="unknown":
            raise ValueError("Unexpected C2 token")
        self.ids.append(i)
        if self.n>before:
            self.elements_seen.append(i)

    def evidence(self):
        return dict(prefix=self.ids[:],phase=self.phase,header=self.header,n=self.n,
                    covered=sorted(self.covered),coverage_bits=self.coverage_bits,keys=sorted(self.keys),
                    u=self.u,v=self.v,duplicates=self.duplicates,declared_species=self.elements_seen[:],
                    eos_legal=self.ready(2),terminal=self.phase=="ended")


def filter_native(logits,legal, *, c0=False):
    """P15 frozen order: /T, C2 mask, top-k with ties, shifted top-p, softmax."""
    from infer import filtered
    z=logits.reshape(-1,len(VOCAB))/D["temperature"]
    if not c0:
        mask=np.ones(z.shape,dtype=bool)
        for j,t in enumerate(legal):
            if not t:
                raise ValueError("Empty C2 mask")
            mask[j,list(t)]=False
        z=z.masked_fill(torch.from_numpy(mask).to(z.device),float("-inf"))
    return torch.softmax(filtered(z,D["top_k"],D["top_p"]),dim=-1)


def choose(p,rng):
    cumulative=np.cumsum(p,dtype=np.float64)
    # Round-off at the right edge may only extend the last supported token.
    last=int(np.flatnonzero(p>0)[-1])
    cumulative[last:]=1.
    return min(last,int(np.searchsorted(cumulative,rng.random(),side="right")))


def commit(p,q,token,rng):
    if q[token]<=0 or not np.isfinite(q[token]):
        raise ValueError("Proposal token outside q support")
    if p[token]>=q[token] or (p[token]>0 and rng.random()<p[token]/q[token]):
        return token,True
    residual=np.maximum(p-q,0.)
    if residual.sum()<=0:
        raise ArithmeticError("Rejection with zero residual mass violates the probability contract")
    return choose(normalize(residual),rng),False


def certificate(p,q):
    shared=np.minimum(p,q)
    remainder=np.maximum(p-q,0.)
    reject=np.maximum(q-p,0.).sum()
    if reject==0:
        np.testing.assert_allclose(remainder,0,atol=2e-15,rtol=0)
        recovered=shared
    else:
        recovered=shared+reject*normalize(remainder)
    return np.sum(shared),np.max(np.abs(recovered-p))
