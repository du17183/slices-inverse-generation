"""Binary quality grid archive with structural identity across all cells."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import monotonic
import math
import warnings

import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.cluster.hierarchy import linkage,fcluster
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure,Composition
from slices.core import SLICES
from constraints import Grammar, ELEMENTS,State
from mbr28 import fingerprint,medoids
from select31 import mean_frame,greedy
from descriptor34 import Descriptor,vector
from gen34 import verify_prefix
from io34 import A,DATA,STOI,EOS,VOCAB,WINDOW,db,read,dump,decode_completion,P32,check_frozen,rng

def load_struct(r):
    return Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))

class Reference:
    def __init__(self):
        self.idx=defaultdict(list)
        self.held_sequences=set()
        for r in db():
            self.idx[r["Composition"],r["Split"]].append(r)
            if r["Split"]!="train":
                self.held_sequences.add(r["SLICES"].strip())
        self.cached={}
        self.match=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    def fit(self,a,b):
        return self.match.fit(a,b) and self.match.fit(b,a)
    def compare(self,s,split):
        key=s.composition.reduced_formula,split
        if key not in self.cached:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.cached[key]=[Structure.from_str(r["CIF"],fmt="cif") for r in self.idx[key]]
        return any(self.fit(s,t) for t in self.cached[key])
    def reserved_composition(self,seq):
        terms=seq.split()
        i=next((i for i,x in enumerate(terms) if x in ELEMENTS),None)
        names=[]
        if i is not None:
            for word in terms[i:]:
                if word not in ELEMENTS:
                    break
                names.append(word)
        if not names:
            return False
        c=Composition({e:names.count(e) for e in set(names)}).reduced_formula
        return bool(self.idx[c,"val"] or self.idx[c,"test"])

class Archive:
    def __init__(self,descriptor,ref):
        self.ref=ref
        self.map=descriptor
        self.cells={}
        self.seen=defaultdict(list)
        self.eligible=[]
        self.receipts=[]
        self.parser=SLICES(relax_model="none")
    def add(self,r):
        sid=r["sample_id"]
        status=dict(sample_id=sid,valid=r["reasonable"],added=False,cell=None)
        self.receipts.append(status)
        if not r["reasonable"]:
            status["reason"]=r["status"]
            return
        body,first,code=decode_completion(r["token_ids"])
        if code!="OK" or first!=r["first_eos"]:
            raise ValueError("Invalid endpoint identity")
        s=load_struct(r)
        if body in self.ref.held_sequences or self.ref.compare(s,"val") or self.ref.compare(s,"test"):
            status["reason"]="HELDOUT_EXCLUDED"
            return
        c=s.composition.reduced_formula
        duplicate=next((t for t,w in self.seen[c] if self.ref.fit(s,w)),None)
        if duplicate is not None:
            status.update(reason="STRUCTURE_DUPLICATE",duplicates=duplicate)
            return
        self.seen[c].append((sid,s))
        f=fingerprint(s)
        xy=self.map.position(vector(f))
        cell=self.map.cell(xy)
        try:
            canonical=self.parser.get_canonical_SLICES(body,strategy=4)
        except Exception as e:
            canonical=None
            status["canonical_error"]=repr(e)
        item=dict(sample_id=sid,raw=r,xy=xy.tolist(),cell=cell,feature=[f[0].tolist(),f[1].tolist(),f[2]],
            independent=mean_frame(s).tolist(),novel=not self.ref.compare(s,"train"),canonical=canonical,quality=1)
        self.eligible.append(item)
        status["cell"]=cell
        if cell not in self.cells:
            self.cells[cell]=item
            status.update(added=True,reason="NEW_CELL")
        else:
            status["reason"]="BINARY_TIE_KEEP_FIRST"

def cutoff(tokens,frac,g):
    s=State(g)
    p=[]
    for i,t in enumerate(tokens,1):
        if t==EOS:
            break
        s.append(VOCAB[t])
        if s.phase=="edge" and i<len(tokens)-1 and s.allowed(WINDOW-i,2):
            p.append(i)
    if not p:
        raise RuntimeError("No complete-edge mutation boundary before EOS")
    cut=min(p,key=lambda j:(abs(j-frac*(len(tokens)-1)),j))
    return tokens[:cut]

def geom(items):
    if len(items)<2:
        return None,None,None,1 if items else 0
    f,e,v=map(np.array,zip(*(x["feature"] for x in items),strict=True))
    d=1-np.clip(.75*(f@f.T)+.15*(e@e.T)+.10*np.exp(-abs(np.log(v[:,None]/v[None,:]))),0,1)
    np.fill_diagonal(d,0.)
    independent=pdist(np.array([r["independent"] for r in items]))/np.sqrt(12)
    clusters=fcluster(linkage(independent,method="average"),A["geometry_cluster_distance"],criterion="distance")
    return d,float(d[np.triu_indices(len(d),1)].mean()),float(np.where(np.eye(len(d)),np.inf,d).min(1).mean()),len(set(clusters))

def controls(archive,n,key):
    p=archive.eligible
    m=min(n,len(p))
    if m<2:
        return {f"Q{i}":p for i in range(4)}
    s,_,_,_=geom(p)
    val=np.array([1-.15*math.log1p(x["raw"]["lattice_condition"])+.1*bool(x["raw"]["relax_converged"]) for x in p])
    ids=np.arange(len(p))
    maps={
        "Q0":rng("select",key).permutation(ids)[:m],
        "Q1":greedy(s,val,m),
        "Q2":medoids(1-s,np.full(len(ids),1/len(ids)),ids,m)
    }
    out={name:[p[i] for i in choice] for name,choice in maps.items()}
    out["Q3"]=list(archive.cells.values())[:m]
    return out

def summarize(items):
    _,mean,nn,clusters=geom(items)
    return dict(output_count=len(items),occupied=len({tuple(x["cell"]) for x in items}),geometry=mean,
         nearest=nn,clusters=clusters,novel=sum(x["novel"] for x in items),qd_score=len({tuple(x["cell"]) for x in items}),
         strings=len({x["raw"]["slices"] for x in items}),canonical_count=len({x["canonical"] for x in items if x["canonical"] is not None}),
         canonical_fail=sum(x["canonical"] is None for x in items),
         selected_ids=[x["sample_id"] for x in items])

def cpu_gate():
    from descriptor34 import Descriptor
    desc=read(DATA/"descriptor_gate.json")
    g=Grammar(STOI)
    path=P32/"runs/pilot/M0/outcomes.json"
    check_frozen(P32,path)
    source=[r for r in read(path) if r["arm"]=="C2" and r["reasonable"]]
    chosen=[source[i] for i in sorted(rng("prefix_check").choice(len(source),48,replace=False))]
    checks=0
    lengths=defaultdict(list)
    for r in chosen:
        horizon=r["token_ids"][:r["first_eos"]+1]
        for frac in A["cut_fractions"]:
            s=cutoff(horizon,frac,g)
            q=verify_prefix(g,s,reference=True)
            masks=verify_prefix(g,s,reference=True)
            assert q.evidence()==masks.evidence() and q.phase=="edge"
            assert q.n>0 and EOS not in s
            lengths[frac].append(len(s))
            checks+=1
    bank=Archive(Descriptor(read(DATA/"behavior_pca.json")),Reference())
    for r in chosen[:12]:
        bank.add(r)
    n=len(bank.cells)
    for r in chosen[:12]:
        bank.add(r)
    assert n==len(bank.cells) and len(bank.eligible)<=12
    explicit=sum(r["reason"]=="STRUCTURE_DUPLICATE" for r in bank.receipts)
    assert explicit>0 and n>0
    dump(DATA/"map_cpu_gate.json",dict(passed=desc["passed"],prefix_branches=checks,source_requests=len(chosen),
          cutoff_lens={str(k):v for k,v in lengths.items()},archive_cpu_cells=n,confirmed_duplicate_replays=explicit))
    print("MAP CPU",desc["passed"],checks,n,explicit,flush=True)

if __name__=="__main__":
    cpu_gate()
