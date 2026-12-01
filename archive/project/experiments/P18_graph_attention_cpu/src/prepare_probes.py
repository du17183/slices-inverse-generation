"""Build packed causal features from observable prefixes, and labels separately."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
import os

import numpy as np
from scipy import sparse

from common import HERE, LIMIT, dump, load, vocab
from constraints import Grammar
from prefix_graph import PrefixGraph

ROLES=("BOS","SymmetryHeader","AtomNode","EndpointU","EndpointV","PeriodicEdgeLabel","EOS","PAD","invalid","EOS_INCOMPLETE")
PHASES=("header","atoms","edge","second","image","ended","unknown")
OPT=json.loads((HERE/"configs/probe_solver.json").read_text())
W=OPT["local_window"]
V=183
N=20
PAIR=N*N
T_DIM=8+len(PHASES)+21+W*(V+len(ROLES))
G_DIM=36+7*N+N*V+PAIR*2
GRAMMAR=None


def setup():
    global GRAMMAR
    GRAMMAR=Grammar(vocab())
    assert set(GRAMMAR.indices.values())==set(range(N))


class SparseRows:
    def __init__(self,features):
        self.x=[]
        self.cols=[]
        self.rows=[0]
        self.features=features

    def add(self,items):
        for i,v in sorted(items.items()):
            if v:
                self.cols.append(i)
                self.x.append(v)
        self.rows.append(len(self.x))

    def save(self,key):
        array=sparse.csr_matrix((np.asarray(self.x,dtype=np.float32),
            np.asarray(self.cols,dtype=np.int32),np.asarray(self.rows,dtype=np.int64)),
            shape=(len(self.rows)-1,self.features))
        sparse.save_npz(key,array)


def text_features(p,seen):
    position=seen/LIMIT
    t={0:position,1:position**2,2:1-position,3:min(seen,32)/32,4:np.log1p(seen)/np.log(416),
       5:float(seen%3==0),6:float(seen%3==1),7:float(seen%3==2),
       8+PHASES.index(p.phase):1,
       8+len(PHASES)+min(20,len(p.symbols)):1}
    start=8+len(PHASES)+21
    for offset,x in enumerate(reversed(p.entities[-W:])):
        i=start+offset*(V+len(ROLES))
        if x.token_id is not None:
            t[i+x.token_id]=1
        t[i+V+ROLES.index(x.role)]=1
    return t


def graph_features(p):
    n=len(p.symbols)
    c=len(p.current_cov)
    e=len(p.lex.keys)
    u=p.partial[0] if p.partial else None
    anchor=u if u is not None else (p.edges[-1][0] if p.edges else None)
    phase=PHASES.index(p.phase)
    z={phase:1,7:n/20,8:c/20,9:(n-c)/20,10:e/140,11:len(p.edges)/140,12:p.components/20,
       13:max(e-n+p.components,0)/140,14:len(p.partial)/2,
       15:float(p.c2_eos),16:float(e>=3),17:float(n==c and n>0),18:float(u is not None)}
    for j,count in enumerate(p.axis_counts):
        z[19+j]=float(count>0)
        z[22+j]=float(count)/140
    for i,symbol in enumerate(p.symbols):
        if i>=N: # corpus never visits this state
            raise RuntimeError("Declared node is outside frozen vocabulary")
        root=p.root(i)
        g=36+7*i
        d=int(p.distance[i,anchor]) if anchor is not None else 127
        z.update({g:1,g+1:int(i in p.current_cov),g+2:min(p.degree[i],30)/30,
                  g+3:p.component_sizes[root]/20,g+4:(1/(1+d) if d!=127 else 0),
                  g+5:float(anchor is not None and p.translated[i,anchor]),g+6:float(u==i)})
        z[36+7*N+i*V+p.g.stoi[symbol]]=1
    base=36+7*N+N*V
    for a,b in p.adj:
        z[base+N*a+b]=1
        if p.translated[a,b]:
            z[base+PAIR+N*a+b]=1
    return z


def oracle(p):
    # Prefix feasibility uses the same native validator with observable words.
    # These early exits are literal necessary branches at core.py:503/510/519.
    if not p.c2_eos or len(p.lex.keys)-len(p.symbols)+p.components<3 or not p.axis_counts.all():
        return False
    return p.eos()


def choice(p,word,index):
    phase=p.phase
    if word not in p.g.indices or phase not in {"atoms","edge","second"}:
        return dict(role=0,endpoint=-1,mask_bits=0,was_covered=-1,references_declared=-1)
    node=p.g.indices[word]
    legal=p.lex.allowed(LIMIT-index,2)
    mask=sum(1<<p.g.indices[x] for x in legal if x in p.g.indices)
    assert mask&(1<<node), (index,word,phase)
    return dict(role=2 if phase=="second" else 1,endpoint=node,mask_bits=mask,
                references_declared=int(node<len(p.symbols)),was_covered=int(node in p.current_cov))


def example(e,text,graph):
    p=PrefixGraph(GRAMMAR)
    p.feed(">")
    labels=[]
    for count,word in enumerate((*e.words,"<")):
        closed=oracle(p)
        tk=text_features(p,count)
        gf=graph_features(p)
        reachable=not p.impossible(LIMIT-count)
        row=dict(group=e.group,split=e.split,consumed=count,phase=p.phase,nodes=len(p.symbols),
                 edges=len(p.edges),n_covered=len(p.current_cov),components=p.components,
                 unresolved=list(p.partial),native_eos=int(closed),c2_eos=int(p.c2_eos),
                 impossible=int(not reachable),next_token=word,can_predict=int(count<LIMIT),
                 **choice(p,word,count))
        # Compute supervision from the next fully timestamped edge. It is attached
        # after the input features, and never referenced by either encoder.
        row["edge_adds_coverage"]=-1
        if row["role"]:
            a=row["endpoint"] if row["role"]==1 else p.partial[0]
            b=p.g.indices[e.words[count+1]] if row["role"]==1 else row["endpoint"]
            row["edge_adds_coverage"]=int(a not in p.current_cov or b not in p.current_cov)
        text.add(tk)
        graph.add(gf)
        labels.append(row)
        p.feed(word)
    current=len(labels)-1
    assert labels[current]["native_eos"] and not labels[current]["impossible"],e.group
    final_edges=labels[current]["edges"]
    for i in range(len(labels)-1,-1,-1):
        row=labels[i]
        if row["native_eos"]:
            current=i
        row["tokens_to_first_legal"]=current-i
        row["edges_to_first_legal"]=labels[current]["edges"]-row["edges"]
        row["logged_edges_after_first_legal"]=final_edges-labels[current]["edges"]
    return labels,p.entities


def shard(pair):
    shard_idx,entries=pair
    directory=HERE/"data/shards"/f"{shard_idx:02d}"
    directory.mkdir()
    text,graph=SparseRows(T_DIM),SparseRows(G_DIM)
    n=0
    with gzip.open(directory/"prefix_labels.jsonl.gz","xt") as labels_file, gzip.open(
            directory/"mapping.jsonl.gz","wt") as mapping:
        for e in entries:
            labels,entities=example(e,text,graph)
            for r in labels:
                labels_file.write(json.dumps(r,separators=(",",":"),ensure_ascii=False)+"\n")
            mapping.write(json.dumps(dict(group=e.group,split=e.split,tokens=[asdict(x) for x in entities]),
                                     separators=(",",":"),ensure_ascii=False)+"\n")
            n+=len(labels)
    text.save(directory/"P0_text.npz")
    graph.save(directory/"P1_graph.npz")
    return dict(shard=shard_idx,examples=len(entries),rows=n)


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert (HERE/"data/parser_audit.json").is_file() and (HERE/"data/parser_fixtures.json").is_file()
    examples=load()
    width=OPT["shards"]
    (HERE/"data/shards").mkdir()
    groups=[(i,examples[i::width]) for i in range(width)]
    results=[]
    with ProcessPoolExecutor(max_workers=OPT["parallel_workers"],initializer=setup) as workers:
        for row in workers.map(shard,groups):
            results.append(row)
            print(row,flush=True)
    dump("data/feature_manifest.json",dict(shards=results,feature_dims=[T_DIM,G_DIM],source_test_opened=False))
