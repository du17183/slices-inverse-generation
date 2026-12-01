"""Domain-limited P10 graph equivalence and independent CIF invariance probes."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import warnings
import numpy as np
from pymatgen.core import Structure
from p65 import *
from reference65 import raw_references,matcher,pair
from event43 import G,read_events,BOS,EOS

P10=ROOT.parent/'experiments/20261121_compute-1_mattergpt_p10/src'
sys.path.insert(0,str(P10))
from voltage_graph import Graph,equivalent
sys.path.remove(str(P10))
BANK={}

def graph(text):
    ev=read_events([BOS,*[G.stoi[w] for w in text.split()],EOS])
    return Graph.from_edges([e[5][1] for e in ev if e[1]=='NODE'],
       [(e[5][0],e[5][1],e[5][3]) for e in ev if e[1]=='EDGE'])

def variants(x):
    rand=np.random.default_rng(6502)
    p=rand.permutation(len(x.symbols)).tolist()
    y=x.relabel(p)
    yield 'node_renumber',y
    yield 'edge_reorder_reverse',Graph.from_edges(x.symbols,[(j,i,[-v for v in t]) for i,j,t in reversed(x.edges)])
    u=np.asarray([[1,0,1],[0,1,0],[0,0,1]])
    yield 'GL3Z_shear',Graph.from_edges(x.symbols,[(i,j,u@t) for i,j,t in x.edges])
    sh=rand.integers(-1,2,size=(len(x.symbols),3))
    yield 'node_image_switching',Graph.from_edges(x.symbols,[(i,j,np.array(t)+sh[j]-sh[i]) for i,j,t in x.edges])

def cell(f):
    warnings.filterwarnings('ignore',module='pymatgen')
    x=read(f)['rows']; obs=[]; inv=[]
    for a in x:
        r=dict(id=a['id'],arm=f.stem,supervised=None,external=None,E3_equivalence=a.get('match'))
        if not a['graph_sha']:
            r['status']='NOT_PARSED_BY_FROZEN_EVENT_GRAMMAR'
            obs.append(r);continue
        text=read(P64/a['archive'])['slices']
        g=graph(text)
        r['status']='PARSED'
        for ss in ('supervised','external'):
            unknown=0
            for rid,v in BANK.get((ss,g.bucket),[]):
                if sorted(v.symbols)!=sorted(g.symbols):continue
                e=equivalent(g,v)
                if e.verdict=='EQUAL':
                    r[ss]=rid
                    break
                unknown+=e.verdict=='UNKNOWN'
            r['unresolved_'+ss]=unknown
        obs.append(r)
        if len(inv)<1 and a['reasonable']:
            variants_records={k:equivalent(g,v).verdict for k,v in variants(g)}
            s=Structure.from_dict(read(P64/a['end_path']))
            coords=s.frac_coords
            rng=np.random.default_rng(6503)
            p=rng.permutation(len(s))
            shift=rng.integers(-1,2,size=coords.shape)
            U=np.asarray([[1,0,1],[0,1,0],[0,0,1]])
            symm=s.get_space_group_info()[1]
            v=dict(node_reorder=Structure(s.lattice,[s[i].specie for i in p],coords[p]),
                   global_translation=Structure(s.lattice,s.species,coords+.137),
                   periodic_image=Structure(s.lattice,s.species,coords+shift),
                   basis_shear=Structure(EMAIL_REDACTED,s.species,EMAIL_REDACTED(U)))
            geometry={k:bool(pair(matcher(),s,b)[0]) for k,b in v.items()}
            inv.append(dict(cell=f.stem,sample=a['id'],spacegroup=symm,graph=variants_records,geometry=geometry))
    return obs,inv

def main():
    cpu(); warnings.filterwarnings('ignore',module='pymatgen')
    tally=Counter()
    for k,r in raw_references().items():
        try:
            g=graph(r['tokens'])
            BANK.setdefault((r['collection'],g.bucket),[]).append((k,g))
            tally['parsed_'+r['collection']]+=1
        except (ValueError,KeyError,AssertionError):
            tally['unparsed_'+r['collection']]+=1
    result=[]
    events=[]
    with ProcessPoolExecutor(max_workers=18) as p:
        for a,i in p.map(cell,sorted((H/'statistics/cells').glob('*.json')),chunksize=1):
            result.extend(a);events.extend(i)
    table('reference_library/graph_lookup.csv',result)
    write('reference_library/graph_audit_summary.json',dict(reference_parser=tally,fixtures=events,
        results=dict(Counter((r['status'] if r['status']!='PARSED' else
             'E2_MATCH' if r['supervised'] or r['external'] else
             'E2_UNRESOLVED' if r.get('unresolved_supervised',0) or r.get('unresolved_external',0) else
             'E2_NO_MATCH_AMONG_PARSED_SAME_CELL') for r in result)),
        tested_P10_source=str(P10/'voltage_graph.py'),tested_P10_SHA=sha(P10/'voltage_graph.py')))
    print('Audited reference graph matches',tally,len(result),flush=True)

if __name__=='__main__': main()
