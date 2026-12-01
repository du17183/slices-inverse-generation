from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import time
import statistics as st

from common62 import E,H,ARMS,sid,sha,write
from data45 import START, START_SHA, get
from serialize62 import build,BOS,EOS,G


def main():
    assert sha(START)==START_SHA
    starting=time.monotonic()
    raw={phase:get('A_'+phase) for phase in ('train','val')}
    # P43 archived events only for train/val. Replay the held-out CSV with the same codec.
    with (E/'P27_pretrain_transfer/data_manifest/A_test.csv').open() as f:
        raw['test']=[dict(group=r['Group_ID'],energy=float(r['Energy']),system=r['Crystal_System'],
                          ids=[BOS,*[G.stoi[t] for t in r['SLICES'].split()],EOS]) for r in csv.DictReader(f)]
    assert tuple(map(len,raw.values()))==(1847,238,238)
    owners={}
    ids={}
    cross=[]
    data={}
    for phase,rows in raw.items():
        with ProcessPoolExecutor(max_workers=12) as pool:
            data[phase]=list(pool.map(build,rows,chunksize=8))
        for row in data[phase]:
            orbit=row['orbit']
            g=row['group']
            if orbit in owners and owners[orbit][0]!=phase:
                cross.append((orbit,owners[orbit],(phase,g)))
            owners.setdefault(orbit,(phase,g))
            assert g not in ids
            ids[g]=phase
        write(f'serialization/{phase}.json',data[phase])
        print(phase,len(rows),time.monotonic()-starting,flush=True)
    write('metrics/split_collisions.json',cross)
    assert not cross, 'An exact same-basis graph orbit crossed the frozen split'
    val=data['val']
    score={a:(sum(r['views'][a]['c2'] is not None for r in val),
              st.mean(r['views'][a]['locality']['J'] for r in val if r['views'][a]['locality']['J'] is not None)) for a in ('BFS','DFS')}
    traversal=min(score,key=lambda x:(*score[x],x))
    stats={}
    for phase,rows in data.items():
        stats[phase]={}
        for a in ('A0','A1','BFS','DFS','BFS_TLS','DFS_TLS'):
            v=[r['views'][a] for r in rows]
            agg={k:st.mean(x['locality'][k] for x in v if x['locality'][k] is not None) for k in v[0]['locality']}
            agg['no_dependencies']=sum(x['locality']['pairs']==0 for x in v)
            agg['c2_fail']=sum(x['c2'] is not None for x in v)
            agg['c2_accept_changed']=sum((x['c2'] is None)!=(r['views']['A0']['c2'] is None) for r,x in zip(rows,v,strict=True))
            stats[phase][a]=agg
        write(f'equivalent_views/{phase}.json',[
            dict(group=r['group'],energy=r['energy'],system=r['system'],orbit=r['orbit'],
                 A0=r['views']['A0']['ids'],A1=r['views']['A1']['ids'],A2=r['views'][traversal]['ids'],
                 A3=r['views'][traversal+'_TLS']['ids'],K=2 if r['multi'] else 1) for r in rows])
    data_source={str(E/'P27_pretrain_transfer/data_manifest'/f'A_{k}.csv'):
                 sha(E/'P27_pretrain_transfer/data_manifest'/f'A_{k}.csv') for k in raw}
    lock=dict(counts={a:len(v) for a,v in raw.items()},traversal=traversal,validation_traversal=score,K=2,
              unique_view_counts={a:dict(Counter(2 if r['multi'] else 1 for r in v)) for a,v in data.items()},
              metrics=stats,checkpoint=str(START),start_sha=START_SHA,source_hashes=data_source,
              view_hashes={a:sha(H/f'equivalent_views/{a}.json') for a in raw},
              raw_order_hashes={a:sha(H/f'serialization/{a}.json') for a in raw},wall_s=time.monotonic()-starting)
    write('manifests/data_lock.json',lock)
    print('frozen',traversal,lock['unique_view_counts'],flush=True)


if __name__=='__main__':
    main()
