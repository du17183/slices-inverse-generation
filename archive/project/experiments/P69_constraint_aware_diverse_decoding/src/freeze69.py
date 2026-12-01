"""Seal all RNG and weight identities before candidate generation."""
from p69 import *
import sys
import numpy as np
from event43 import G

def generate_roster(panel,n,draws):
    items=[]
    for d in range(draws):
        for slot in range(n):
            index=d*n+slot
            group=slot//GBATCH
            c=SYSTEMS[(slot//5)%len(SYSTEMS)]
            seed=sid('decode',panel,group,d)%(2**31)
            items.append(dict(candidate_id=index,request_id=f'P69-{panel}-{d}-{slot:04d}',
                target_system=c,condition={'formation_energy_per_atom':-1.},
                crystal_group=f'{panel}:batch-{group:03d}',request_group=group,sampling_seed=seed,
                block=d*((n+GBATCH-1)//GBATCH)+group,slot=slot,draw=d))
    return items

def main():
    old=read(P62/'manifests/generation_lock.json')
    cfg=old['weights']
    weights={'Frozen':cfg['FROZEN'],'K2':cfg['K2']}
    assert all(sha(x['path'])==x['sha'] for x in weights.values())
    prior=E/'P68_conditional_transformer_vae'
    c=read(prior/'manifests/input_lock.json')
    assert all(a[0]<=-1<=a[1] for a in c['condition_support'].values()) and len(c['condition_support'])==7
    for n in (500,300):
        pool=generate_roster(f'test{n}',n,4)
        write(f'manifests/test_{n}_pool.json',pool)
        write(f'manifests/test_{n}_single.json',pool[:n])
    write('manifests/development.json',generate_roster('development',64,4))
    write('manifests/smoke.json',generate_roster('benchmark',32,1))
    files=[H/'reports/P69_preregistered_analysis.md',H/'manifests/user_protocol.md',
           E/'baseline_eform_seed42/vocab.json',H/'src/partial69.py',H/'src/mechanism69.py']
    write('manifests/input_lock.json',dict(weights=weights,files={str(p):sha(p) for p in files},
         rosters={p.name:sha(p) for p in (H/'manifests').glob('*.json') if p.name!='input_lock.json'},
         supports=c['condition_support'],model_base='MatterGPT v4.0.2',vocab_size=len(G.stoi),
         maximum=415,conditions=['eform=-1.0',*SYSTEMS],temperature={'original':.9,'strong':1.08},top_k=50,top_p=.9,
         gate=read('metrics/mechanism_gate.json')))

if __name__=='__main__':main()
