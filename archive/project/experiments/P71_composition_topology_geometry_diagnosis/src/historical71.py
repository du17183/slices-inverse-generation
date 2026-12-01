"""Recompute P70 pooled and request-level distances from verified raw manifests."""
from collections import Counter
from math import comb
import os
import subprocess
import numpy as np
from common71 import *


def main():
    host()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=P70,check=True)
    data=read(P70/'geometry/catalogue_index.json')
    tape=read(P70/'structures/P30_response_records.json')
    old=read(P70/'statistics/P30_analysis.json')
    exact=read(P70/'statistics/admission_decomposition.json')
    with np.load(P70/'geometry/frozen_distances.npz',allow_pickle=False) as arc:
        d,match,unknown=map(arc.__getitem__,('distance','E3','E3_unknown'))
    x,y=[{(r['group'],r['slot']):r['catalogue_position'] for r in data if r['arm']==a} for a in ARMS]
    pairs=sorted(x.keys()&y.keys())
    rr0=[x[k] for k in pairs]
    request_rr2=[y[k] for k in pairs]
    unique=[]
    for i in sorted(y.values()):
        if not (match[i,unique].any() or unknown[i,unique].any()):unique.append(i)
    alias={i:i if i in unique else min(u for u in unique if match[i,u]) for i in request_rr2}
    common=sorted(set(alias.values()))
    new=sorted(set(unique)-set(common))
    assert (len(x),len(y),len(rr0),len(common),len(new),len(unique))==(83,247,83,83,163,246)
    def dist(ix):
        u,v=np.triu_indices(len(ix),1)
        m=d[np.ix_(ix,ix)]
        return float(m[u,v].mean())
    part=[dist(common),dist(new),float(d[np.ix_(common,new)].mean())]
    weights=[comb(len(common),2),comb(len(new),2),len(common)*len(new)]
    total=float(np.average(part,weights=weights))
    assert abs(total-dist(unique))<1e-13 and abs(total-old['arms']['C2']['pair'])<1e-13
    p0={(r['group'],r['slot']):r for r in tape if r['arm']=='C0'}
    attrs=[]
    for i in [*common,*new]:
        r=data[i]
        peer=p0[r['group'],r['slot']]
        attrs.append(dict(id_C2=r['sample_id'],id_C0=peer['sample_id'],C0_status=peer['status'],
            part='common' if i in common else 'new',catalogue_position=i,formula=r['formula'],
            nsites=r['n_atoms'],volume=r['volume_A3'],E2=r['graph_family'],C2_CIF=r['cif']['path'],cif_sha=r['cif']['sha256'],
            origin_for_common=None if i not in common else next(data[k]['sample_id'] for k,u in alias.items() if u==i)))
    table('historical_audit/P70_endpoint_identity.csv',attrs)
    np.savez_compressed(H/'geometry/P70_common_new.npz',distance=d[np.ix_(common,new)],
                         common=np.array([data[i]['sample_id'] for i in common]),
                         new=np.array([data[i]['sample_id'] for i in new]))
    src=[P70/'SHA256SUMS',P70/'manifests/P30_C0_original_requests.json',P70/'manifests/P30_C2_original_requests.json',
         P70/'manifests/P30_request_pairing.csv',P70/'geometry/catalogue_index.json',P70/'geometry/frozen_distances.npz',
         P70/'structures/structure_matcher.csv',P70/'manifests/reference_library.csv',P69/'metrics/statistics.json',
         P70/'statistics/admission_decomposition.json',P70/'source_audit/protocol_identity.json']
    write('manifests/historical_inputs.json',[identity(f) for f in src])
    write('historical_audit/P70_recomputed.json',dict(requests=len(tape),common0=dist(rr0),common2_request=dist(request_rr2),
          common2_E3=part[0],new2=part[1],cross=part[2],E3_full=total,recomputed_diff=total-old['arms']['C2']['pair'],
          raw_C2=dist(sorted(y.values())),weights=weights,aliases=exact['representative_aliases'],
          status={a:dict(Counter(r['status'] for r in tape if r['arm']==a)) for a in ARMS},
          E2_unique={a:old['arms'][a]['graph_classes'] for a in ARMS}, reference={a:(old['arms'][a]['strict'],old['arms'][a]['expanded']) for a in ARMS},
          P70_comp_layers=old['exact']['shared'],P70_layers_ge2=old['exact']['both_ge2']))
    print('historical SHA PASS; cross',part[2],'closure',total,flush=True)


if __name__=='__main__':main()
