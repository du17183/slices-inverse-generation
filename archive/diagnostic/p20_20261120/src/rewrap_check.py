"""Distinguish format clipping from underlying integer-edge equality."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import warnings

import numpy as np
from pymatgen.core import Structure
from slices.core import SLICES

from p20_common import OLD,OUT,actual_encoder,direct_graph,gkeys,read,save,store
from periodic_relation import IDENTITY,check_witness
from perturb_assets import structure


def exceeds(g):
    return sum(max(abs(c) for c in v)>1 for i,j,v in gkeys(g))


def one(row):
    cid=row["unit"]
    ident={k:row[k] for k in ("unit","candidate_id","subset","stage")}
    try:
        s=structure(row)
        first=direct_graph(s)
        offsets=np.floor(s.frac_coords).astype(int)
        wrapped=Structure(s.lattice,s.species,s.frac_coords-offsets)
        second=direct_graph(wrapped)
        witness=check_witness(first,second,list(range(len(s))),IDENTITY,offsets.tolist())
        return dict(**ident,status="PASS",n_unwrapped_outside=exceeds(first),
                    n_wrapped_outside=exceeds(second),exact_known_gauge=witness,n_edges=len(gkeys(first)))
    except Exception as e:
        return dict(**ident,status="UNAVAILABLE",error=f"{type(e).__name__}: {e}")


def main():
    warnings.filterwarnings("ignore")
    rows=read(OLD/"perturbation_manifest.json")
    with ProcessPoolExecutor(max_workers=10) as p:
        result=list(p.map(one,rows,chunksize=4))
    store(OUT/"rewrap_clipping_control.csv",result)
    by=defaultdict(list)
    for row in result:
        by[row["subset"],row["stage"]].append(row)
    summary={}
    for (part,stage),rs in sorted(by.items()):
        found=[r for r in rs if r["status"]=="PASS"]
        summary[part+"|"+stage]=dict(n=len(rs),n_valid=len(found),known_exact_gauge=sum(r["exact_known_gauge"] for r in found),
                                    unwrapped=sum(r["n_unwrapped_outside"]>0 for r in found),
                                    wrapped=sum(r["n_wrapped_outside"]>0 for r in found))
    save(OUT/"rewrap_summary.json",summary)


if __name__=="__main__":
    main()
