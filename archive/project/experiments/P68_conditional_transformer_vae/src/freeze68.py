from p68 import *
import numpy as np
from event43 import G
from model27 import model, read_weight

def main():
    if (H/'manifests/input_lock.json').exists():
        raise FileExistsError('input lock already sealed')
    data = {k: P66/f'serialization/{k}_views.json' for k in ('train','val','test')}
    tr, va, te = (read(path) for path in data.values())
    assert [len(s) for s in (tr,va,te)] == [1847,238,238]
    assert len({r['group'] for s in (tr,va,te) for r in s}) == len(tr)+len(va)+len(te)
    energies = np.array([r['energy'] for r in tr])
    mean, sd = float(energies.mean()), float(energies.std())
    support = {s: sorted(r['energy'] for r in tr if r['system']==s) for s in SYSTEMS}
    systems = [s for s,l in support.items() if l and min(l)<=-1.<=max(l)]
    assert len(systems)>0
    assert G.stoi['<'] != G.stoi['>'] and len(G.stoi)==183
    init=Path(read(P66/'manifests/input_lock.json')['init'])
    sha_init='ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e'
    assert sha(init)==sha_init
    refs=read(P62/'manifests/generation_lock.json')['weights']
    weights={a:{**refs['FROZEN'], 'kind':'original'} for a in ('A0','A5')}
    assert sha(weights['A0']['path'])==weights['A0']['sha']
    for a,k in [('A4','K2'),('W3','W3')]:
        weights[a]={**refs[k], 'kind':'mtp'}
        assert sha(weights[a]['path'])==weights[a]['sha']
    rng=np.random.default_rng(sid('batch',SEED))
    tape=np.stack([rng.choice(len(tr),BATCH,replace=False) for _ in range(2000)])
    np.save(H/'manifests/batch.npy',tape)
    for mode,n in [('common',500),('smoke',32),('posterior',40),('interpolation',20),('condition_low',40),('condition_high',40)]:
        items=[]
        for i in range(n):
            b=i//GBATCH
            s=systems[(i//5)%len(systems)]
            ref=None;t=-1.
            rng_group = ('condition' if mode.startswith('condition_') else mode)
            if mode=='posterior':
                r=va[i]
                s,t,ref=r['system'],r['energy'],r['group']
            elif mode.startswith('condition_'):
                t=float(np.quantile(support[s],.25 if mode.endswith('low') else .75))
            items.append(dict(candidate_id=i,request_id=f'P68-{mode}-{i:04d}',crystal_group=ref,
                target_system=s,condition={'formation_energy_per_atom':t},block=b,
                request_group=b,sampling_seed=sid('token',rng_group,b)%(2**31)))
        write(f'manifests/requests_{mode}.json',items)
    key_sources=[Path(__file__),H/'src/p68.py',H/'src/latent68.py',
                 H/'manifests/user_protocol.md',H/'reports/P68_preregistered_analysis.md']
    lock=dict(data={k:dict(path=str(p),sha=sha(p)) for k,p in data.items()},
              mean=mean,sd=sd,condition_support={k:[min(v),max(v),len(v)] for k,v in support.items() if v},
              init=str(init),init_sha=sha_init,weights=weights,steps=2000,batch=BATCH,seed=SEED,
              cpu_seed=sid(SEED,'init'),train_rng=sid(SEED,'train'),batch_sha=sha(H/'manifests/batch.npy'),
              expected_tokens=int(sum(2*(len(tr[j]['A0'])-1) for j in tape.ravel())),
              expected_structures=int(tape.size*2),
              rosters={p.stem:sha(p) for p in (H/'manifests').glob('requests_*.json')},
              source={str(p):sha(p) for p in key_sources})
    write('manifests/input_lock.json',lock)
    print(lock['expected_tokens'],lock['expected_structures'],len(systems),mean,sd)
if __name__=='__main__':main()
