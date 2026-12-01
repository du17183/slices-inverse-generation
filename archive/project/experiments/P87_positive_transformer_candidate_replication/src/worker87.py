"""Bind P86's validated implementations to P87's separate seed-specific roots."""
import os
import sys

from common87 import ROOT,activate

stage, seed, *work=sys.argv[1:]
out=activate(int(seed))
if stage=="train":
    assert len(work)==1
    import train87_impl
    train87_impl.train(work[0])
elif stage=="generate":
    assert len(work)>=1
    import generate86
    from generation_identity87 import bind
    bind(generate86,int(seed))
    for phase in work:
        generate86.run(phase)
elif stage=="diagnostic":
    assert len(work)==1
    import generate86
    from generation_identity87 import bind
    bind(generate86,int(seed))
    from interventions87 import run
    run(work[0])
else:
    raise ValueError(stage)
