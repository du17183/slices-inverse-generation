"""Fresh full-corpus native terminal revalidation, with exact text identity."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time

from inputs import ROOT,corpus,digest,write_csv,write_json
from prefix_parser import Terminator

term=None


def init():
    global term
    term=Terminator()


def once(row):
    ident,text,old=row
    return {"id":ident,"sha256":digest(text),"old_strict":old["strict"],
            "p5_pinned_native_strict":term.native(text)}


if __name__=="__main__":
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        out=list(pool.map(once,corpus(),chunksize=8))
    write_csv(ROOT/"replay/native_revalidation.csv",out)
    bad=[r for r in out if r["old_strict"]!=r["p5_pinned_native_strict"]]
    write_json(ROOT/"replay/native_revalidation_summary.json",
               {"mismatches":bad,"n":len(out),"native_true":sum(r["p5_pinned_native_strict"] for r in out),
                "wall_s":time.monotonic()-start})
    print(len(out),len(bad),flush=True)
    assert not bad
