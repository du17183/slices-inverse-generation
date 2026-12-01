"""CPU parity on a finite PSD example for the pinned PoolDPP sampler."""
import importlib.util
import numpy as np

from io31 import DATA,HERE,dump
from select31 import k_subsets,law


def main():
    file=HERE/"external/pool-dpp/src/dpp/stable.py"
    spec=importlib.util.spec_from_file_location("pinned_pooldpp",file)
    stable=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stable)
    kernel=np.array([[1.,.9,.0],[.9,1.,.1],[.0,.1,1.]])
    l,u=np.linalg.eigh(kernel)
    phi=u*np.sqrt(l)
    triples=k_subsets(3,2)
    weights=np.log([1.,2.,.8])
    expected=law(kernel,triples,weights)
    sampler=stable.StableKDPP(weights,phi,2)
    np.random.seed(311122)
    support={tuple(a):i for i,a in enumerate(triples)}
    freq=np.zeros(len(support))
    for _ in range(6000):
        selected=sampler.sample()
        j=support[tuple(sorted(selected))]
        freq[j]+=1
    empirical=freq/freq.sum()
    assert np.max(abs(empirical-expected))<.025
    dump(DATA/"official_sampler_fixture.json",dict(exact=expected.tolist(),
         upstream_empirical=empirical.tolist(),draws=6000,seed=311122,passes=True))
    print("POOL-DPP UPSTREAM CPU FIXTURE PASS",flush=True)

if __name__=="__main__":
    main()
