"""Training-only categorical drafts with common C2 probability transforms."""
from collections import Counter,defaultdict
import math

import numpy as np
import torch
from constraints import Grammar
from io33 import EXP,DATA,VOCAB,STOI,BOS,EOS,WINDOW,digest,dump,rows,check_frozen,normalize
from mask30 import Masks
from policy33 import Cursor,filter_native


def graph_key(s):
    phase=s.phase
    c=min(3,len(s.covered)*4//max(1,s.n))
    e=min(4,int(math.log2(1+len(s.keys))))
    n=min(5,s.n//4)
    ref=()
    if phase in ("second","image"):
        ref=(s.elements_seen[s.u],s.u in s.covered)
    if phase=="image":
        ref+= (s.v==s.u,s.elements_seen[s.v],s.v in s.covered)
    return phase,n,c,e,ref


def broad_key(s):
    return s.phase,min(5,s.n//4),min(3,len(s.covered)*4//max(1,s.n))


class Draft:
    def __init__(self,g):
        self.g=g
        self.local=defaultdict(Counter)
        self.prefix=defaultdict(Counter)
        self.graph=defaultdict(Counter)
        self.broad=defaultdict(Counter)

    def fit(self,source):
        tokens=0
        masks=Masks(self.g)
        unsupported=0
        for row in source:
            line=[BOS]
            x=Cursor(self.g)
            target=[*[STOI[w] for w in row["SLICES"].strip().split()],EOS]
            if len(target)>WINDOW:
                raise ValueError("Training sequence outside frozen window")
            for token in target:
                if token not in masks.allowed_ids(x,WINDOW-len(x.ids)):
                    unsupported+=1
                    break
                for n in range(min(5,len(line))+1):
                    k=tuple(line[-n:]) if n else ()
                    self.local[k][token]+=1
                if len(line)<=12:
                    self.prefix[tuple(line)][token]+=1
                self.graph[graph_key(x)][token]+=1
                self.broad[broad_key(x)][token]+=1
                x.push(token)
                line.append(token)
                tokens+=1
        return dict(training_rows=len(source),training_committed_tokens=tokens,
            incompatible_suffixes_excluded=unsupported,ngram_contexts=len(self.local),
            exact_prefix_contexts=len(self.prefix),specific_graph_contexts=len(self.graph),coarse_contexts=len(self.broad))

    @staticmethod
    def add(z,table,mult):
        if table:
            token=np.fromiter(table.keys(),dtype=int)
            values=np.fromiter(table.values(),dtype=float)
            z[token]+=mult*values/values.sum()

    def p(self,s,allowed,variant):
        if len(allowed)==1:
            z=np.zeros(len(VOCAB),dtype=np.float64)
            z[allowed[0]]=1.
            return z
        z=self.logits(s,variant)
        return normalize(filter_native(torch.from_numpy(z),[allowed])[0].numpy())

    def logits(self,s,variant):
        z=np.full(len(VOCAB),.001)
        context=(BOS,*s.ids[-5:]) if len(s.ids)<5 else tuple(s.ids[-5:])
        for n in range(len(context)+1):
            t=self.local.get(context[-n:] if n else ())
            self.add(z,t,min(18,2**n)*min(1.,sum(t.values())/8) if t else 0)
        if len(s.ids)<12:
            t=self.prefix.get((BOS,*s.ids))
            self.add(z,t,min(2.,sum(t.values())/8) if t else 0)
        if variant=="D1":
            for table,key,weight in ((self.broad,broad_key(s),3.),(self.graph,graph_key(s),8.)):
                t=table.get(key)
                self.add(z,t,weight*min(1.,sum(t.values())/8) if t else 0)
        elif variant!="D0":
            raise ValueError("Unknown draft")
        return np.log(z).astype(np.float32)


def build():
    archive=EXP/"P27_pretrain_transfer"
    p=archive/"data_manifest"
    names=("A_train.csv","A_val.csv","A_test.csv")
    sh={k:check_frozen(archive,p/k) for k in names}
    train,dev,test=(rows(p/k) for k in names)
    ids=[{r["Group_ID"] for r in split} for split in (train,dev,test)]
    assert len(train)==1847 and all(not ids[i]&ids[j] for i,j in ((0,1),(0,2),(1,2)))
    cif=[{r["CIF_SHA256"] for r in split} for split in (train,dev,test)]
    assert all(not cif[i]&cif[j] for i,j in ((0,1),(0,2),(1,2)))
    d=Draft(Grammar(STOI))
    result=d.fit(train)
    return d,dict(**result,hashes=sh,groups=[len(i) for i in ids],strict_split=True)
