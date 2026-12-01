"""Recompute all P66 input views, native graph certificates and reference offsets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import subprocess
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from event43 import G,BOS,EOS
from nrls67 import Graph,variants,offsets
from serialize62 import objective,c2_replay
from p67 import *
from slices.core import SLICES


def nat(ids,fix):
    vec=object.__new__(SLICES)
    vec.from_SLICES(' '.join(G.itos[t] for t in ids[1:-1]),strategy=4,fix_duplicate_edge=fix)
    return (vec.space_group_num,tuple(vec.atom_symbols),Counter((int(u),int(v),tuple(map(int,r)))
                  for (u,v),r in zip(vec.edge_indices,vec.to_jimages,strict=True)))


def normalize(edges):
    vals={(u,v,t) if u<=v else (v,u,tuple(-x for x in t)) for (u,v,t) in edges}
    return Counter(vals)


def measure(g,order,links):
    off=offsets(g)
    gaps=objective(order,links)[1]
    refs={k:[d for a in off for typ,_,_,d in a['values'] if typ==k] for k in ('U','V')}
    ref=refs['U']+refs['V']
    def vals(q):
        return dict(n=len(q),mean=float(np.mean(q)),med=float(np.median(q)),p90=float(np.percentile(q,90)),
                    p95=float(np.percentile(q,95)),maximum=max(q),
                    **{f'count_{n}':sum(x>=n for x in q) for n in (128,256,384)})
    return dict(nodes=off,distances=refs,all=vals(ref),U=vals(refs['U']),V=vals(refs['V']),
        event=dict(n=len(gaps),mean=float(np.mean(gaps)) if gaps else None,
          p95=float(np.percentile(gaps,95)) if gaps else None,maximum=max(gaps) if gaps else None),
        event_gaps=gaps)


def edges(g):
    return [dict(identity=i,U=e[5][0],V=e[5][1],periodic=e[5][2],voltage=e[5][3],
                 token_ids=e[4],span=e[2:4]) for i,e in enumerate(g.edges)]


def audit(item):
    split,r=item
    g=Graph.parse(r['A0'],audit=True)
    base_label,base_symbols,base_native=nat(g.tokens,False)
    native_fixed=nat(g.tokens,True)[2]
    if base_native!=g.directed() or native_fixed!=normalize(base_native):
        raise ValueError('Original native parser does not match event multiset')
    choices,links,changes,proposals,bound=variants(g,r['group'])
    m=len(g.edges)
    cert=dict(group=r['group'],split=split,system=r['system'],orbit=r['orbit'],
        source_tokens=g.tokens,original_slices=' '.join(G.itos[t] for t in g.tokens[1:-1]),
        original_to_original=list(range(len(g.nodes))),source_elements=list(base_symbols),native_space_group=base_label,
        original_edges=edges(g),dependency=[sorted(l) for l in links],ref_cost_lower_numerator=bound,
        NRLS_swap_trace=changes,NRLS_proposals=proposals,views={})
    data=[]
    for key,(nodes,ev,sort_cpu_s) in choices.items():
        errors=[]
        t=perf_counter()
        seq,mapping=g.encode(nodes,ev)
        encode_s=perf_counter()-t
        view=dict(node_order=nodes,old_to_new=[mapping[v] for v in range(len(g.nodes))],edge_order=ev,token_ids=seq,
                  sort_s=sort_cpu_s,encode_s=encode_s)
        cert['views'][key]=view
        if key in ('B0','B1','B2') and seq!=r[{'B0':'A0','B1':'A2','B2':'A3'}[key]]:
            errors.append('Tokens do not reproduce frozen P66')
        try:
            z=Graph.parse(seq,audit=True)
        except (ValueError,AssertionError,KeyError) as exc:
            view.update(c2=None,errors=errors+[f'Parser {exc!r}'])
            continue
        q=c2_replay(seq)
        view['c2']=q
        if q is not None: errors.append(f'C2 {q!r}')
        try:
            g.verify(z,mapping)
            native_label,elements,native_edges=nat(seq,False)
            expected=Counter({(mapping[u],mapping[v],t):c for (u,v,t),c in base_native.items()})
            expected_elements=[base_symbols[v] for v in nodes]
            raw_ok=native_label==base_label and list(elements)==expected_elements and native_edges==expected
            norm_ok=nat(seq,True)[2]==normalize(expected)
            if not raw_ok or not norm_ok: errors.append('Native remapping mismatch')
            flatten=measure(z,ev,links)
            total=sum(flatten['distances']['U'])+sum(flatten['distances']['V'])
            if key in ('B3','B5','DegreeSpan') and total!=bound:
                errors.append(f'Analytical reference minimum mismatch: {total} vs {bound}')
            view.update(mapped_elements=list(elements),mapped_edges=edges(z),native_raw_equal=raw_ok,native_dedup_equal=norm_ok,
                offsets=flatten,ref_sum=total,thresholds={'nodes':len(z.nodes),'edges':m},errors=errors)
            j=flatten['event']['mean'] or 0.
            view['normalized_joint']=.5*(flatten['all']['mean']/len(seq)+j/max(1,m-1))
            for role in ('all','U','V'):
                data.append(dict(split=split,group=r['group'],method=key,role=role,nodes=len(z.nodes),edges=m,tokens=len(seq),
                    **flatten[role],event_mean=flatten['event']['mean'],event_p95=flatten['event']['p95'],
                    event_bandwidth=flatten['event']['maximum'],sort_s=sort_cpu_s,encode_s=encode_s,
                    c2=q is None,parser=True,native=raw_ok and norm_ok,passed=not errors))
        except (ValueError,AssertionError,KeyError) as exc:
            view['errors']=errors+[f'Graph {exc!r}']
    if cert['views']['B3']['ref_sum']!=cert['views']['B5']['ref_sum']:
        raise ValueError('Proof of separability failed on archived sample')
    return cert,data


def main():
    cpu()
    subprocess.run(['sha256sum','-c','manifests/preregister.sha256'],cwd=H,check=True)
    p66files=[P66/f'serialization/{s}_views.json' for s in COUNTS]
    ref=P66/'manifests/reference_library.csv'
    freeze=read(P66/'manifests/input_lock.json')
    identity={str(p):sha(p) for p in [P43/'scripts/event43.py',P62/'src/serialize62.py',
        E/'P30_constrained_curriculum/src/mask30.py',ROOT/'p15_20261122/src/constraints.py',
        ROOT/'repositories/SLICES-v4.0.2/src/slices/core.py',E/'baseline_eform_seed42/vocab.json',
        E/'P28_fudge_mbr/src/readout28.py',ROOT/'repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/dataset.py',
        P66/'reports/P66_final_decision.md',P66/'manifests/input_lock.json',
        P65/'reference_library/exposure_summary.json',ref,*p66files]}
    for p in [ref,*p66files]:
        assert identity[str(p)]==freeze['local_files'][str(p.relative_to(P66))]
    assert sha(freeze['init'])==freeze['init_sha']
    a=read(P66/'manifests/input_lock.json')
    write('manifests/input_lock.json',dict(sources=identity,checkpoint=a['init'],checkpoint_sha=a['init_sha'],
        splits=COUNTS,n_reference_strict=1903,n_reference_expanded=23583,seed_proposed_gpu=301))
    groups={}; orbits={}
    csv_rows=[]
    with ProcessPoolExecutor(max_workers=28) as pool:
        for split,n in COUNTS.items():
            begin=perf_counter()
            data=read(P66/f'serialization/{split}_views.json')
            assert len(data)==n
            for r in data:
                k=r['group']
                assert k not in groups
                groups[k]=split
                assert orbits.setdefault(r['orbit'],split)==split
            out=list(pool.map(audit,((split,r) for r in data),chunksize=4))
            cert=[r for r,_ in out]
            for _,mg in out: csv_rows+=mg
            write(f'graph_mapping/{split}_certificates.json',cert)
            write(f'serialization/{split}_tokens.json',[dict(group=a['group'],system=a['system'],energy=b['energy'],
                **{k:v['token_ids'] for k,v in a['views'].items()}) for a,b in zip(cert,data,strict=True)])
            counts=Counter(k for g in cert for k,v in g['views'].items() if not v['errors'])
            print(split,n,counts,round(perf_counter()-begin,3),flush=True)
    table('metrics/offsets_by_structure.csv',csv_rows)
    write('metrics/cpu_certificate_receipt.json',dict(graph_groups=len(groups),splits=COUNTS,methods=list(METHODS),
        successful_measurements=len(csv_rows),extent=len(groups)*len(METHODS)))
    write('manifests/split_groups.json',groups)

if __name__=='__main__': main()
