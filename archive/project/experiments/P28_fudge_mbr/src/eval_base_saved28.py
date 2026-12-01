"""Reconstruct saved base-smoke requests with the frozen CPU evaluator."""
from concurrent.futures import ProcessPoolExecutor
import time
from io28 import HERE,MODES,dump,read
from structure_eval import init,calculate


def main():
    root=HERE/"data/fudge_unconditional_base"
    records=[(str(root/d),r) for d in MODES for r in read(root/d/"raw_samples.json")]
    s=HERE/"runtime/base_reconstruction_replay"
    s.mkdir()
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(s,)) as pool:
        out=list(pool.map(calculate,records))
    dump(root/"outcomes.json",out)
    by={}
    for mode in MODES:
        children=[r for r in out if r["arm"]==mode]
        by[mode]=dict(n=len(children),parsed=sum(r["parse_ok"] for r in children),
            graph_ok=sum(r["native_graph_ok"] for r in children),reasonable=sum(r["reasonable"] for r in children),
            eos=sum(r["first_eos"] is not None for r in children))
    dump(root/"summary.json",dict(counts=by,wall_s=time.monotonic()-started,from_existing_samples=True))
    print("CPU base reconstruction",by,flush=True)

if __name__=="__main__":
    main()
