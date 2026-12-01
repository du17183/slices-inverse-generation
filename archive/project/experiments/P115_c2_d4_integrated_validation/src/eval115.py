"""Use unchanged P111 evaluator code with only the new result directory rebound."""
import sys
from core115 import D,save

kind,stage=sys.argv[1:]
if kind=="p96":
    import reconstruct111 as backend
    from concurrent.futures import ThreadPoolExecutor

    original=backend.geometry110.ThreadPoolExecutor
    count=4
    def limited(max_workers):
        return ThreadPoolExecutor(max_workers=min(count,max_workers))
    backend.geometry110.ThreadPoolExecutor=limited
    backend.D=D
    try:
        backend.main(stage)
    finally:
        backend.geometry110.ThreadPoolExecutor=original
    save(D/stage/"cpu_schedule.json",dict(actual_p96_workers=count, original_requested=16,
         initialization_timeout_s=120,per_structure_timeout_s=90))
elif kind in ("p0","alignn"):
    import property111 as backend
    backend.D=D
    backend.main(stage,kind)
elif kind=="metrics":
    import metrics111 as backend
    backend.D=D
    backend.prepare(stage)
else:
    raise ValueError(kind)
