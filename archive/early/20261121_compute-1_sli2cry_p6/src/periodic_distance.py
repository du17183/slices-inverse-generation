"""Verify minimum periodic distances with a finite, norm-derived self-image bound."""
from itertools import product
import csv

import numpy as np
from pymatgen.core import Structure

from profile_stage2 import ROOT, load_rows


def short_image(lattice):
    basis=lattice.get_lll_reduced_lattice().matrix
    radius=np.linalg.norm(basis,axis=1).min()
    upper=np.floor(radius*np.linalg.norm(np.linalg.inv(basis),axis=0)+1e-9).astype(int)
    if np.prod(2*upper.astype(object)+1)>100000:
        raise RuntimeError("unexpected reduced-cell enumeration size")
    images=np.asarray(list(product(*(range(-u,u+1) for u in upper))))
    reduced=images[np.any(images,axis=1)]
    if not len(reduced):
        raise RuntimeError("periodic self-image search empty")
    return np.linalg.norm(reduced@basis,axis=1).min(),upper.tolist()


def main():
    path=ROOT/"optimization"
    out=[]
    for row in load_rows(path/"optimize_raw.jsonl"):
        if row["status"]!="FINISHED":
            continue
        s=Structure.from_dict(row["endpoint"])
        self_image,box=short_image(s.lattice)
        dmin=np.where(np.eye(len(s),dtype=bool),np.inf,s.distance_matrix).min()
        exact=min(self_image,dmin)
        approx=row["shortest_periodic_ang"]
        out.append(dict(id=row["id"],arm=row["arm"],self_image_min_ang=self_image,
                        inter_site_min_ang=dmin if np.isfinite(dmin) else "",
                        exact_min_ang=exact,prior_min_ang=approx,
                        absolute_difference_ang=abs(exact-approx),lllbasis_bound=box))
    with (path/"periodic_distance_audit.csv").open("x",newline="") as stream:
        csvout=csv.DictWriter(stream,fieldnames=out[0])
        csvout.writeheader()
        csvout.writerows(out)
    print("distance audits",len(out),"max absolute difference",
          max(r["absolute_difference_ang"] for r in out))


if __name__=="__main__":
    main()

