"""P88-ready controls for exact per-minibatch AdaMTP supervision matching."""
from hashlib import sha256
import numpy as np

def masks(reference, lengths, mode, train_seed, step):
    d=np.asarray(reference)
    lengths=np.asarray(lengths)
    assert d.ndim==2 and lengths.shape==(len(d),) and np.issubdtype(lengths.dtype,np.integer)
    assert (0<=d).all() and (d<=3).all() and np.all((1<=lengths)&(lengths<=d.shape[1]))
    assert mode in ("random","fixed")
    rng_seed=int.from_bytes(sha256(f"P87-matched-aux:{train_seed}:{step}:{mode}".encode()).digest()[:8],"big")
    rng=np.random.default_rng(rng_seed)
    def pick(choices,n):
        if n==0:
            return choices[:0]
        if mode=="random":
            return rng.choice(choices,n,replace=False)
        index=((2*np.arange(n,dtype=np.int64)+1)*len(choices))//(2*n)
        return choices[index]
    valid=[np.arange(d.shape[1])[None,:]<lengths[:,None]-off+1 for off in (2,3)]
    counts=[int((mask&(d>=off)).sum()) for mask,off in zip(valid,(2,3),strict=True)]
    mask3=pick(np.flatnonzero(valid[1].ravel()),counts[1])
    choices2=np.setdiff1d(np.flatnonzero(valid[0].ravel()),mask3,assume_unique=True)
    mask2=pick(choices2,counts[0]-counts[1])
    out=np.zeros(d.size,dtype=np.uint8)
    out[mask2]=2
    out[mask3]=3
    out=out.reshape(d.shape)
    assert counts==[int((mask&(out>=off)).sum()) for mask,off in zip(valid,(2,3),strict=True)]
    return out

if __name__=="__main__":
    s=np.random.default_rng(33)
    for _ in range(25):
        v=s.integers(0,4,(9,40),dtype=np.uint8)
        n=s.integers(1,41,len(v))
        for mode in ("random","fixed"):
            a=masks(v,n,mode,8701,1)
            assert np.array_equal(a,masks(v,n,mode,8701,1))
    print("Per-minibatch offset-matched controls PASS")
