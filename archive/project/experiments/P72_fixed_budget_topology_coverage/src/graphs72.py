"""Extract frozen-graph features and certify topology against P65 reference SLICES."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import itertools
import multiprocessing as mp
import os
import signal
import time
import warnings

import networkx as nx
from slices.core import SLICES
from graph65 import Graph,equivalent
from reference65 import raw_references
from common72 import *

TARGET={}
REFS={}
UNREAD={}
PARSER=None

def native_graph(text):
    global PARSER
    if PARSER is None:PARSER=object.__new__(SLICES)
    PARSER.from_SLICES(text,strategy=4,fix_duplicate_edge=False)
    edges=[(int(u),int(v),tuple(map(int,t))) for (u,v),t in
           zip(PARSER.edge_indices,PARSER.to_jimages,strict=True)]
    nodes=list(PARSER.atom_symbols)
    if not nodes or not edges:raise ValueError('incomplete periodic voltage graph')
    if any(u<0 or v<0 or u>=len(nodes) or v>=len(nodes) for u,v,t in edges):
        raise ValueError('periodic edge endpoint')
    return graph_from_record(nodes,edges)

def graph_from_record(symbols,edges):
    edges=[(u,v,tuple(t)) for u,v,t in edges]
    bundles=tuple(sorted(min((u,v,t),(v,u,tuple(-a for a in t))) for u,v,t in edges))
    return Graph(tuple(symbols),bundles)

def expire(*_):raise TimeoutError('Uses P71 per-comparison deadline')

@lru_cache(maxsize=8192)
def guarded(a,b):
    if a==b:return 'EQUAL','identical canonically oriented multigraph'
    orig=signal.signal(signal.SIGALRM,expire)
    signal.setitimer(signal.ITIMER_REAL,15)
    try:
        q=equivalent(a,b)
        return q.verdict,vars(q)
    except Exception as e:return 'UNKNOWN',f'{type(e).__name__}: {e}'
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,orig)

def novelty(item):
    qid,g,form=item
    out=dict(E2=qid,formula=form)
    for collection in ('supervised','external'):
        holes=[dict(reference=x[0],error=x[1]) for x in UNREAD.get((form,collection),())]
        results=[]
        hit=None
        for reference,h in REFS.get((form,collection,g.bucket),()):
            verdict,proof=guarded(g,h)
            results.append(dict(reference=reference,status=verdict,witness=proof))
            if verdict=='EQUAL':
                hit=reference
                break
        unresolved=sum(r['status']=='UNKNOWN' for r in results)+len(holes)
        out[collection]=dict(status='MATCHED' if hit else 'UNKNOWN' if unresolved else 'NOT_FOUND',
                             match=hit,unresolved=unresolved,parse_failures=holes,candidates=results)
    return out

def size_label(n):
    return '1-6' if n<=6 else '7-12' if n<=12 else '13-20' if n<=20 else '21+'

def meanscale(d):
    return '0-<4' if d<4 else '4-<8' if d<8 else '8-<12' if d<12 else '12+'

def features(q):
    raw=q['directed_edges']
    n=len(q['graph_symbols'])
    g=nx.MultiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from([(u,v) for u,v,_ in raw])
    degrees=dict(g.degree())
    d=2*len(raw)/n
    im=Counter(sum(x!=0 for x in t) for _,_,t in raw)
    main_image=min(im,key=lambda k:(-im[k],k))
    words=Counter(tuple(t) for _,_,t in raw)
    bundles=Counter((min(u,v),max(u,v)) for u,v,_ in raw)
    parallel=sum(v-1 for v in bundles.values())
    loops=sum(u==v for u,v,_ in raw)
    comp=n and nx.number_connected_components(g)
    strength='zero' if parallel==0 else 'low<.5' if parallel/len(raw)<.5 else 'high>=.5'
    sizes=sorted(map(len,nx.connected_components(g)))
    family=(size_label(n),meanscale(d),comp,bool(loops),strength,int(main_image))
    condensed=[]
    for i in g.nodes:
        label=(degrees[i],sum(g.number_of_edges(i,j) for j in g[i] if i==j),
               tuple(sorted((degrees[j],g.number_of_edges(i,j)) for j in g[i] if i!=j)))
        condensed.append(label)
    coarse=json.dumps(family,separators=(',',':'))
    local=hashlib.sha256(repr(sorted(condensed)).encode()).hexdigest()
    return dict(index=None,sample_id=q['sample_id'],arm=q['arm'],E2=q['E2_group'],
                formula=q['formula'],n_nodes=n,labels=dict(Counter(q['graph_symbols'])),
                edge_count=len(raw),distinct_edge_count=len({(u,v,tuple(t)) for u,v,t in q['normalized_multigraph']}),
                degree_each=degrees,degree_signature=sorted(degrees.values()),degree_average=d,
                component_count=comp,component_sizes=sizes,parallel_extra=parallel,loop_count=loops,
                shift_hamming_counts=im,native_shift_labels={','.join(map(str,k)):v for k,v in sorted(words.items())},
                local_signature=local,mode_shift_dimension=int(main_image),family=coarse,
                E2_prefilter_bucket=Graph(tuple(q['graph_symbols']),tuple((u,v,tuple(t))
                     for u,v,t in q['normalized_multigraph'])).bucket)

def main():
    cpu()
    warnings.filterwarnings('ignore',module='pymatgen')
    t=time.monotonic()
    data=read('structure_identity/natural_catalogue.json')
    ids=read('structure_identity/arms.json')
    flags=defaultdict(Counter)
    for i,r in enumerate(data):
        k=r['E2_group']
        assert k is not None
        TARGET.setdefault(k,(graph_from_record(r['graph_symbols'],r['directed_edges']),r['formula']))
    formula={r['formula'] for r in data}
    frozen={r['group']:r for r in rows(P70/'manifests/reference_library.csv')}
    bank=raw_references()
    assert len(bank)==len(frozen)==23583
    for k,v in bank.items():
        assert v['cif_sha']==frozen[k]['cif_sha'] and v['collection']==frozen[k]['collection']
        collection=v['collection']
        flags[collection]['frozen']+=1
        if v['formula'] not in formula:continue
        flags[collection]['queried_formula']+=1
        try:g=native_graph(v['tokens'])
        except Exception as e:
            UNREAD.setdefault((v['formula'],collection),[]).append((k,repr(e)))
            flags[collection]['unparsed']+=1
            continue
        flags[collection]['parsed']+=1
        REFS.setdefault((v['formula'],collection,g.bucket),[]).append((k,g))
    batch=[(k,g,f) for k,(g,f) in sorted(TARGET.items())]
    print('Prepared',len(batch),'E2 classes against checked reference labels',dict(flags),flush=True)
    workers=max(4,min(10,int((len(os.sched_getaffinity(0))/2-os.getloadavg()[0])*.7)))
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        classification=list(pool.map(novelty,batch,chunksize=4))
    write('periodic_graph/reference_E2_witnesses.json',classification)
    facts=[dict(features(r),index=i) for i,r in enumerate(data)]
    pooled=Counter(facts[i]['family'] for v in ids.values() for i in v['unique'])
    for r in facts:
        r['pooled_family_frequency']=pooled[r['family']]
        r['rare_family']=1<=pooled[r['family']]<=5
    write('periodic_graph/native_graph_features.json',facts)
    write('periodic_graph/receipt.json',dict(reference=flags,graphs=len(batch),pool_families=len(pooled),
          rare_families=sum(1<=v<=5 for v in pooled.values()),workers=workers,seconds=time.monotonic()-t,
          per_arm={a:{k:Counter(c[k]['status'] for c in classification if c['E2'] in
                                {data[i]['E2_group'] for i in v['unique']}) for k in ('supervised','external')}
                  for a,v in ids.items()}))
    print('Topology references and native features complete',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
