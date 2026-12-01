"""Reorder frozen Strategy-4 tokens by a certified node bijection and edge permutation."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import random
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee,connected_components

from event43 import BOS,EOS,G,read_events,serialized
from serialize62 import dependencies,traverse,optimize,objective,c2_replay
from p67 import seed


@dataclass
class Graph:
    tokens: list
    header: list
    nodes: list
    edges: list

    @classmethod
    def parse(cls,ids,audit=False):
        events=read_events(ids,audit=audit)
        if serialized(events)!=list(ids):
            raise ValueError('Frozen event round-trip differs')
        nodes=[e for e in events if e[1]=='NODE']
        edges=[e for e in events if e[1]=='EDGE']
        header=[e[4][0] for e in events if e[1]=='HEADER']
        if not edges or any(len(e[4])!=1 for e in nodes) or any(len(e[4])!=3 for e in edges):
            raise ValueError('Expected unit declaration tokens and three-token edge events in Strategy-4')
        return cls(list(ids),header,nodes,edges)

    def references(self):
        seen=defaultdict(list)
        for edge in self.edges:
            for k,role in enumerate(('U','V')):
                seen[edge[5][k]].append((role,edge[2]+k,edge[0]))
        return seen

    def symbols(self):
        return [n[5][1] for n in self.nodes]

    def directed(self):
        return Counter((n[5][0],n[5][1],tuple(n[5][3])) for n in self.edges)

    def encode(self,order,edges):
        if sorted(order)!=list(range(len(self.nodes))) or sorted(edges)!=list(range(len(self.edges))):
            raise ValueError('Expected bijective node permutation and edge permutation')
        old_to_new={v:i for i,v in enumerate(order)}
        output=[BOS,*self.header]
        output.extend(self.nodes[i][4][0] for i in order)
        for i in edges:
            e=self.edges[i]
            output.extend(G.stoi[str(old_to_new[j])] for j in e[5][:2])
            output.append(e[4][2])
        output.append(EOS)
        return output,old_to_new

    def verify(self,other,old_to_new):
        old_symbols=self.symbols()
        new_symbols=other.symbols()
        if len(old_symbols)!=len(new_symbols) or any(old_symbols[v]!=new_symbols[w] for v,w in old_to_new.items()):
            raise ValueError('Mapped elements differ')
        expected=Counter({(old_to_new[u],old_to_new[v],t): c for (u,v,t),c in self.directed().items()})
        if self.header!=other.header or expected!=other.directed() or len(self.tokens)!=len(other.tokens):
            raise ValueError('Directed period translations, labels, multiplicity or token budget differ')


def adjacency(g):
    n=len(g.nodes)
    a=np.zeros((n,n),dtype=np.int8)
    for (u,v,_),count in g.directed().items():
        if u!=v:a[u,v]=a[v,u]=1
    return a


def spectral(a):
    out=[]
    k,component=connected_components(csr_matrix(a),directed=False)
    parts=sorted((np.flatnonzero(component==i) for i in range(k)),key=lambda x:x[0])
    for block in parts:
        if len(block)<3:
            out.extend(map(int,block));continue
        t=a[np.ix_(block,block)]
        w,b=np.linalg.eigh(np.diag(t.sum(1))-t)
        basis=b[:,np.isclose(w,w[1],rtol=1e-8,atol=1e-10)]
        q=basis@basis.T
        # Project a fixed input-index ramp into the eigenspace. Orthogonal tie fallback uses the first nonzero projection.
        z=EMAIL_REDACTED(len(block))
        if np.linalg.norm(z)<1e-9:
            z=next(q[:,j] for j in range(len(block)) if np.linalg.norm(q[:,j])>=1e-9)
        out.extend(int(block[j]) for j in sorted(range(len(block)),key=lambda j:(round(float(z[j]),9),int(block[j]))))
    return out


def trace_tls(bfs,links,jref,length):
    order=list(bfs)
    pos={q:i for i,q in enumerate(order)}
    k,gaps=objective(order,links)
    n=len(gaps)
    trace=[]
    calls=0
    for sweep in range(8):
        moved=False
        sweep_order=range(len(order)-1)
        if sweep%2:sweep_order=reversed(sweep_order)
        for i in sweep_order:
            a,b=order[i:i+2]
            calls+=1
            diff=sum(abs(i+1-pos[q])-abs(i-pos[q]) for q in links[a] if q!=b)
            diff+=sum(abs(i-pos[q])-abs(i+1-pos[q]) for q in links[b] if q!=a)
            if diff<0:
                old=k
                k+=diff
                order[i:i+2]=b,a
                pos[a]=i+1
                pos[b]=i
                trace.append(dict(sweep=sweep,slot=i,swap=[a,b],raw_before=old,raw_after=k,
                    normalized_after=.5*jref/length+.5*k/(max(1,n)*max(1,len(order)-1))))
                moved=True
        if not moved:break
    exact=optimize(bfs,links)
    if (order,len(trace),calls)!=exact or objective(order,links)[0]!=k:
        raise ValueError('Trace diverged from original P62 optimizer')
    return order,trace,calls


def reference_numerator(g,order):
    refs=g.references()
    slots=sum(e[2]+e[2]+1 for e in g.edges)
    offset=g.nodes[0][2]
    return slots-sum((offset+i)*len(refs[v]) for i,v in enumerate(order))


def variants(g,group):
    start=time.perf_counter()
    canonical=list(range(len(g.nodes)))
    original=list(range(len(g.edges)))
    control_s=time.perf_counter()-start
    links,_=dependencies(g.edges)
    t=time.perf_counter()
    bfs=traverse(links,g.edges,'BFS'); bfs_s=time.perf_counter()-t
    t=time.perf_counter()
    refs=g.references()
    degree=sorted(canonical,key=lambda v:(len(refs[v]),v))
    bound=reference_numerator(g,degree)
    degree_s=time.perf_counter()-t
    t=time.perf_counter()
    tls,trace,calls=trace_tls(bfs,links,bound/(2*len(original)),len(g.tokens)); tls_s=time.perf_counter()-t
    a=adjacency(g)
    t=time.perf_counter()
    rcm=reverse_cuthill_mckee(csr_matrix(a),symmetric_mode=True).tolist()
    rcm_s=time.perf_counter()-t
    t=time.perf_counter()
    ran=random.Random(seed('nodes',group)).sample(canonical,k=len(canonical))
    rand_s=time.perf_counter()-t
    t=time.perf_counter()
    spec=spectral(a)
    spec_s=time.perf_counter()-t
    result={'B0':(canonical,original,control_s),'B1':(canonical,bfs,bfs_s),'B2':(canonical,tls,bfs_s+tls_s),
            'B3':(degree,original,degree_s),'B4':(rcm,original,rcm_s),
            'B5':(degree,tls,degree_s+bfs_s+tls_s),'Random':(ran,original,rand_s),
            'DegreeSpan':(degree,original,degree_s),'Spectral':(spec,original,spec_s)}
    return result,links,trace,calls,bound


def offsets(g):
    after=g.references()
    stats=[]
    for n in g.nodes:
        v=n[5][0]
        raw=after[v]
        dist=[p-n[2] for role,p,e in raw]
        if not raw or any(d<=0 for d in dist):
            raise ValueError('Invalid declaration reference offset')
        stats.append(dict(node=v,decl=n[2:4],label=n[5][1],U=sum(typ=='U' for typ,p,e in raw),
            V=sum(typ=='V' for typ,p,e in raw),refs=len(raw),first=raw[0][1],last=raw[-1][1],
            mean=sum(p for _,p,_ in raw)/len(raw),furthest=max(dist),values=[(a,b,c,b-n[2]) for a,b,c in raw]))
    return stats
