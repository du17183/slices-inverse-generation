"""Replay the complete archived six-arm token trajectories and stress the boundaries."""
from collections import Counter
from pathlib import Path
import random
import time
import tracemalloc

from constraints import Grammar,State
from io30 import HERE,P16,STOI,WINDOW,dump,jsonl
from mask30 import Masks,Prefix
from readout28 import decode_completion


def mask_ids(s, r):
    return {s.g.stoi[w] for w in s.allowed(r,2)}


def main():
    g=Grammar(STOI)
    cases=[]
    for p in sorted((P16/"runs").glob("*/*.jsonl")):
        if p.stem not in ("C0","C1","N1","N2","C2","C3"):
            continue
        for row in jsonl(p):
            cases.append((row["sample_id"],row["token_ids"]))
    assert len(cases)==1800
    pending=Counter()
    opt=Masks(g)
    start=time.monotonic()
    for uid,tokens in cases:
        r=State(g)
        s=Prefix(g)
        assert len(tokens)==WINDOW
        for j,q in enumerate(tokens):
            n=WINDOW-j
            x=opt.allowed_ids(s,n)
            assert set(x)==mask_ids(r,n),(uid,j,r.phase)
            if j % 17==0:
                for trial in (0,1,3,4,8,17,37,415):
                    assert set(opt.allowed_ids(s,trial))==mask_ids(r,trial),(uid,j,trial)
            assert s.coverage_bits==sum(1<<i for i in r.covered)
            pending[r.phase]+=1
            r.append(g.itos[q])
            s.append(g.itos[q])
        assert (r.phase,r.n,r.duplicates,r.covered)==(s.phase,s.n,s.duplicates,s.covered)
        body,stop,status=decode_completion(tokens)
        assert stop is None or tokens[stop]==g.stoi["<"]
    elapsed=time.monotonic()-start
    rng=random.Random(301122)
    stress=Masks(g)
    space=[(phase,n) for phase in ("atoms","edge","second","image") for n in range(1,21)]
    count=0
    for phase,n in space:
        for j in range(32):
            s=Prefix(g)
            s.phase,s.n,s.u,s.v=phase,n,rng.randrange(n),rng.randrange(n)
            s.covered={i for i in range(n) if rng.random()<j/32}
            s.coverage_bits=sum(1<<i for i in s.covered)
            for t in range(35):
                assert set(stress.allowed_ids(s,t))==mask_ids(s,t)
                count += 1

    # Timed CPU ablations replay the same representative prefixes once per implementation.
    sample=[tokens for _,tokens in cases[::10]]
    matrix=[]
    for variant in ("frozen","types_only","interval_only","interval_plus_lru"):
        times=[]
        for repeat in range(3):
            next_ids=Masks(g,capacity=8192 if variant=="interval_plus_lru" else 0)
            begin=time.perf_counter()
            append_ns=mask_ns=0
            for tokens in sample:
                s=Prefix(g) if variant.startswith("interval") else State(g)
                for i,q in enumerate(tokens):
                    t=time.perf_counter_ns()
                    if variant=="frozen":
                        mask_ids(s,WINDOW-i)
                    elif variant=="types_only":
                        # Scope the lookup to a pre-indexed frozen vocabulary.
                        tuple(g.stoi[w] for w in s.allowed(WINDOW-i,2))
                    else:
                        next_ids.allowed_ids(s,WINDOW-i)
                    mask_ns+=time.perf_counter_ns()-t
                    t=time.perf_counter_ns()
                    s.append(g.itos[q])
                    append_ns+=time.perf_counter_ns()-t
            times.append(dict(seconds=time.perf_counter()-begin,update_ns=append_ns,mask_ns=mask_ns,
                              cached=next_ids.hits,compiled=next_ids.misses,interval=next_ids.saved_intervals))
        matrix.append(dict(mode=variant,tokens=len(sample)*WINDOW,repeats=times))
    tracemalloc.start()
    base=tracemalloc.get_traced_memory()[0]
    small=Masks(g)
    for tokens in sample:
        s=Prefix(g)
        for k,q in enumerate(tokens):
            small.allowed_ids(s,WINDOW-k)
            s.append(g.itos[q])
    current,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dump(HERE/"data/mask_gate.json",dict(pass_gate=True,rows=len(cases),prefixes=sum(pending.values()),
        phases=dict(pending),stress_checks=count,initial_audit_s=elapsed,
        replay_180=matrix,cache_entries=len(small.cache),heap_net_bytes=current-base,heap_peak_bytes=peak-base))
    print("MASK PASS",sum(pending.values()),count,flush=True)

if __name__=="__main__":
    main()
