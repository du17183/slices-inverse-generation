"""Exact voltage state after each completed SLICES edge."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import gcd,log,prod
from itertools import combinations

from common102 import *

Z=(0,0,0)
SIGNS={"-":-1,"o":0,"+":1}
ELEM=set(("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split())

def sum3(a,b):return tuple(x+y for x,y in zip(a,b,strict=True))
def diff3(a,b):return tuple(x-y for x,y in zip(a,b,strict=True))
def neg(a):return tuple(-x for x in a)
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def dot(a,b):return sum(x*y for x,y in zip(a,b,strict=True))

class VoltageForest:
    """Potential of a vertex is its tree lift coordinate relative to its root."""
    def __init__(self,n):
        self.parent=list(range(n))
        self.offset=[Z]*n
        self.size=[1]*n
        self.cycles=[[] for _ in range(n)]
        self.components=n

    def locate(self,i):
        j=self.parent[i]
        if i==j:return i,Z
        root,off=self.locate(j)
        self.offset[i]=sum3(self.offset[i],off)
        self.parent[i]=root
        return root,self.offset[i]

    def add(self,u,v,t):
        i,a=self.locate(u)
        j,b=self.locate(v)
        h=diff3(sum3(a,t),b)
        if i==j:
            if h!=Z:self.cycles[i].append(h)
            return "cycle"
        if self.size[i]<self.size[j]:
            i,j,h=j,i,neg(h)
        self.parent[j]=i
        self.offset[j]=h
        self.size[i]+=self.size[j]
        self.cycles[i].extend(self.cycles[j])
        self.cycles[j]=[]
        self.components-=1
        return "merge"

    def groups(self):
        groups=defaultdict(list)
        for i in range(len(self.parent)):
            groups[self.locate(i)[0]].append(i)
        return groups

@lru_cache(maxsize=24000)
def smith(generators):
    if not generators:return ()
    from sympy import Matrix, ZZ
    from sympy.matrices.normalforms import hermite_normal_form,smith_normal_form
    h=hermite_normal_form(Matrix(generators).T)
    s=smith_normal_form(h,domain=ZZ)
    return tuple(abs(int(s[i,i])) for i in range(min(s.shape)) if s[i,i])

def groups_for(state):
    out=[]
    for i,g in state.groups().items():
        generators=tuple(sorted({min(a,neg(a)) for a in state.cycles[i]}))
        d=smith(generators)
        out.append(dict(nodes=g,rank=len(d),smith=list(d),lift_count=prod(d) if len(d)==3 else "INFINITE"))
    return sorted(out,key=lambda a:a["nodes"])

def parse(text):
    words=text.split()
    start=next((i for i,w in enumerate(words) if w in ELEM),None)
    if start is None:raise ValueError("no element")
    end=start
    while end<len(words) and words[end] in ELEM:end+=1
    tail=words[end:]
    if not tail or len(tail)%3:raise ValueError("incomplete edge")
    elements=tuple(words[start:end])
    edges=[]
    for a,b,v in zip(tail[::3],tail[1::3],tail[2::3]):
        if not (a.isascii() and a.isdecimal() and b.isascii() and b.isdecimal() and max(int(a),int(b))<len(elements)):
            raise ValueError("invalid endpoint")
        if len(v)!=3 or not set(v)<=SIGNS.keys():raise ValueError("invalid voltage")
        edges.append((int(a),int(b),*(SIGNS[t] for t in v)))
    return elements,edges

def composition(elements):
    c=Counter(elements)
    divisor=gcd(*c.values())
    return "|".join(f"{e}:{n//divisor}" for e,n in sorted(c.items()))

def graph_features(elements,edges):
    state=VoltageForest(len(elements))
    # Match P96 normalization, including keeping oriented self-loop labels.
    norm=sorted({e if e[0]<=e[1] else (e[1],e[0],*neg(e[2:])) for e in edges})
    for u,v,*t in norm:
        state.add(u,v,tuple(t))
    vg=groups_for(state)
    n,m,k=len(elements),len(norm),state.components
    frequencies=Counter(elements)
    p=[f/n for f in frequencies.values()]
    axis_support=sum(any(e[2+i] for e in norm) for i in range(3))
    lift=sum(g["lift_count"] for g in vg) if all(isinstance(g["lift_count"],int) for g in vg) else None
    return dict(n=n,m=m,raw_m=len(edges),k=k,axes=axis_support,
      density=m/max(1,n*(n-1)/2),degree=2*m/n,selfloops=sum(e[0]==e[1] for e in norm),
      parallel=m-len({e[:2] for e in norm}),composition_group=composition(elements),
      n_elements=len(frequencies),composition_entropy=-sum(x*log(x) for x in p),max_stoich=max(p),
      incidence_rank=n-k,individual_node_nullity=k,gauge_fixed_relative_dof=3*(k-1),arc_rank=m,
      observation_rank=1,observation_dof=3*(n+2),cycle_count=m-n+k,
      min_cycle_voltage_rank=min(g["rank"] for g in vg),max_cycle_voltage_rank=max(g["rank"] for g in vg),
      sum_cycle_voltage_rank=sum(g["rank"] for g in vg),
      global_cycle_voltage_rank=len(smith(tuple(sorted({min(v,neg(v)) for u in state.cycles for v in u})))),
      finite_lift=lift is not None,lift_count=lift,log_lift_index=log(lift) if lift else 0.,
      max_component_fraction=max(len(g["nodes"]) for g in vg)/n,subgroups=vg)

def chronological(elements,edges):
    state=VoltageForest(len(elements))
    first_full=None
    old_rank=state.components
    rank_increase=0
    subgroup_rank_changes=0
    prev_r=0
    for j,(u,v,*t) in enumerate(edges,1):
        state.add(u,v,tuple(t))
        k=state.components
        rank_increase+=old_rank-k
        old_rank=k
        if first_full is None and k==1:
            first_full=j
        # Real rank of the span of all cycle voltages is at most 3.
        r=rank3(v for a in state.cycles for v in a)
        subgroup_rank_changes+=int(r!=prev_r)
        prev_r=r
    return dict(first_connected_edge=first_full,components_final=old_rank,merges=rank_increase,
                voltage_rank_increases=subgroup_rank_changes)

def rank3(vectors):
    a,b=None,None
    for x in vectors:
        if x==Z:continue
        if a is None:a=x
        elif b is None:
            z=cross(a,x)
            if z!=Z:b=z
        elif dot(b,x):return 3
    return 0 if a is None else 1 if b is None else 2
