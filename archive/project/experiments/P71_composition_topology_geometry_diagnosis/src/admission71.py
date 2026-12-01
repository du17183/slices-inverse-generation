"""Natural P71 mixture audit and size/volume sensitivity of observed unique structures."""
from collections import defaultdict
import numpy as np
from common71 import *
from stats71 import Audit,RNG,counts,groupkey,key_condition,q,avg


def admission(a):
    parts='natural'
    raw={arm:{(a.z[i]['group'],read(a.z[i]['source_row'])['candidate_id']):i
              for i in a.ids[parts,arm]} for arm in ARMS}
    common=set(raw['C0'])&set(raw['C2'])
    out={}
    for arm in ARMS:
        ix=a.unique(list(raw[arm].values())).tolist()
        shared_ids=[raw[arm][k] for k in sorted(common)]
        retained=set()
        unresolved=[]
        for i in shared_ids:
            if i in ix:
                retained.add(i)
            else:
                same=[j for j in ix if a.e3[i,j]==1]
                if same:retained.add(min(same))
                else:unresolved.append(i)
        retained=sorted(retained)
        added=sorted(set(ix)-set(retained))
        data=[]
        for name,id0,id1 in [('both_retained',retained,retained),('retained_added',retained,added),
                             ('both_added',added,added)]:
            if id0==id1:
                x,y=np.triu_indices(len(id0),1)
                d=a.d[np.asarray(id0,dtype=int)[x],np.asarray(id1,dtype=int)[y]]
            else:d=a.d[np.ix_(id0,id1)].ravel()
            data.append(dict(part=name,n_pairs=len(d),mean=float(d.mean()) if len(d) else None))
        n=sum(z['n_pairs'] for z in data)
        pooled=sum(z['n_pairs']*(z['mean'] or 0.) for z in data)/n if n else None
        want=a.geometry(ix)['pair']
        if n:assert abs(pooled-want)<1e-7,(arm,pooled,want)
        out[arm]=dict(common_requests=len(common),reasonable_readable=len(raw[arm]),unique=len(ix),
                 common_groups=len(retained),exclusive_n=len(added),parts=data,unresolved=unresolved,
                 raw_common_geometry=a.geometry(shared_ids)['pair'],pooled=pooled,actual=want,
                 exclusive_composition=counts(a.formula[i] for i in added),
                 exclusive_E2=counts(a.graph[i] for i in added if a.graph[i] is not None),
                 exclusive_sample_ids=[a.z[i]['sample_id'] for i in added])
    return out


def sensitivity(a):
    left,right=[a.unique(a.ids['natural',v]) for v in ARMS]
    rng=np.random.default_rng(RNG+211)
    result=[]
    for dims in ('node_n','volume_bin','node_n_volume_bin'):
        groups=[]
        for ids in (left,right):
            y=defaultdict(list)
            for i in ids:
                x=a.z[i]
                k=(x['task'],key_condition(x),x['system'],x['seed'])
                if dims in ('node_n','node_n_volume_bin'):k+=(x['n_nodes'],)
                if dims in ('volume_bin','node_n_volume_bin'):k+=(groupkey(x,2)[-1],)
                y[k].append(i)
            groups.append(y)
        c,d=groups
        overlap=[(c[k],d[k],min(len(c[k]),len(d[k]))) for k in sorted(c.keys()&d.keys(),key=str)]
        estimates=[]
        if sum(z[2] for z in overlap)>=2:
            for _ in range(1000):
                ids=[np.concatenate([rng.choice(z[k],z[2],replace=False) for z in overlap]).astype(int) for k in (0,1)]
                estimates.append(a.geometry(ids[1])['pair']-a.geometry(ids[0])['pair'])
        result.append(dict(matching=dims,strata=len(overlap),n_each=sum(z[2] for z in overlap),
                     mean_delta=avg(estimates),empirical_interval=q(estimates,[.025,.975])))
    return result


def main():
    host()
    a=Audit()
    write('statistics/natural_admission.json',dict(mixture=admission(a),partial_size_sensitivity=sensitivity(a)))
    print('P71 natural admission mixture and physical-size sensitivity PASS',flush=True)


if __name__=='__main__':main()
