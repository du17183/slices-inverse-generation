"""EconNN diagnostics at fixed geometry and periodic neighbor margin utilities."""
import json
import math

import numpy as np
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import EconNN, _get_mean_fictive_ionic_radius
from pymatgen.core import Structure
from scipy.special import expit

from geometry_common import OUT, PARENT, read_snapshots, strict_json, write_csv
from periodic_graph_equivalence import equivalent
from periodic_graph_validator import Graph, edge_key, parse_text

TOLS = (.10,.15,.20,.25,.30)
CUTOFF = 10.


def graph(s, tol):
    g = StructureGraph.from_local_env_strategy(s,EconNN(tol=tol,cutoff=CUTOFF)).graph
    edges = []
    for i,j,data in g.edges(data=True):
        src = data.get("from_jimage",(0,0,0))
        dst = data.get("to_jimage",(0,0,0))
        edges.append(edge_key(i,j,tuple(int(y-x) for x,y in zip(src,dst,strict=True))))
    return Graph([site.specie.symbol for site in s],sorted(set(edges)))


def scales(s):
    source,target,images,distances=s.get_neighbor_list(CUTOFF)
    out = []
    for i in range(len(s)):
        d = np.asarray(distances[source==i])
        if not len(d) or d.min() <= 1e-8:
            raise ValueError(f"invalid near-neighbor distances on site {i}")
        data=d.tolist()
        r=_get_mean_fictive_ionic_radius(data)
        for _ in range(10000):
            new=_get_mean_fictive_ionic_radius(data,minimum_fir=r)
            if abs(new-r)<=1e-4:
                break
            r=new
        else:
            raise ValueError("MEFIR iteration failed")
        out.append(new)
    # Distances taken directly from the supplied coordinates, verified against
    # pymatgen so the periodic image convention remains independently checked.
    xf=np.asarray(s.frac_coords)
    cell=np.asarray(s.lattice.matrix)
    measured=np.linalg.norm((xf[target]-xf[source]+images)@cell,axis=1)
    if not np.allclose(measured,distances,rtol=0,atol=2e-7):
        raise ValueError("neighbor offsets differ from the original-coordinate gauge")
    pairs={edge_key(int(i),int(j),tuple(int(k) for k in n)):float(d)
           for i,j,n,d in zip(source,target,images,distances,strict=True)}
    return np.array(out),pairs


def threshold(r, tol):
    return r*(1-math.log(tol))**(1/6)


def invariance_control(s,g,include_search=False):
    count=len(g.symbols)
    reverse=np.arange(count)[::-1]
    offsets=np.array([[i%3,-i%2,i%2] for i in range(count)])
    mat=np.array([[1,1,0],[0,1,1],[0,0,1]],int)
    symbols=[g.symbols[i] for i in reverse]
    expected=set()
    reversed_edges=[]
    for i,j,n in g.edges:
        a,b=int(reverse[i]),int(reverse[j])
        shift=np.asarray(n)@mat+offsets[a]-offsets[b]
        expected.add(edge_key(a,b,tuple(map(int,shift))))
        reversed_edges.append((b,a,tuple(map(int,-shift))))
    transformed=Graph(symbols,reversed_edges)
    shifted=np.asarray(s.frac_coords)[reverse]@mat+offsets
    other=Structure(np.linalg.inv(mat)@s.lattice.matrix,[s.species[i] for i in reverse],shifted)
    fresh=graph(other,.20)
    # We know the map, basis and gauge for this positive control. Verify that
    # witness exactly even if the general unknown-map search exhausts its cap.
    assert round(np.linalg.det(mat))==1
    pure_ok=(set(edge_key(*edge) for edge in transformed.edges)==expected)
    fresh_ok=fresh.symbols==symbols and set(fresh.edges)==expected
    status=tuple("EQUIVALENT" if x else "DIFFERENT_WITNESS" for x in (pure_ok,fresh_ok))
    if include_search:
        return (*status,equivalent(g,transformed),equivalent(g,fresh))
    return status


def summarize(s, expected, with_edges=False):
    gs=[graph(s,tol) for tol in TOLS]
    statuses=[equivalent(expected,g) for g in gs]
    result={"exact_fraction":statuses.count("EQUIVALENT")/len(TOLS),
            "equivalence_by_tol":dict(zip((str(x) for x in TOLS),statuses,strict=True))}
    original=set(edge_key(*v) for v in expected.edges)
    current=[set(g.edges) for g in gs]
    # Site-wise retention uses known alignment and the original integer gauge.
    result["literal_edge_recall_by_tol"]={str(t):len(es&original)/max(1,len(original)) for t,es in zip(TOLS,current,strict=True)}
    if not with_edges:
        return result
    radii,near=scales(s)
    names=[str(x) for x in s.species]
    universe=original|set().union(*current)
    # Stable-absent diagnostic uses only nearby plausible competitors.
    universe|={e for e,d in near.items() if abs(d-threshold(max(radii[e[0]],radii[e[1]]),.20))<=.35}
    coords=np.asarray(s.frac_coords)
    cell=np.asarray(s.lattice.matrix)
    rows=[]
    for e in sorted(universe):
        i,j,n=e
        d=float(np.linalg.norm((coords[j]-coords[i]+n)@cell))
        r=max(radii[i],radii[j])
        bounds={str(t):min(threshold(r,t),CUTOFF)-d for t in TOLS}
        count=sum(e in x for x in current)
        low=any(v<0. for v in bounds.values())
        high=any(v>0. for v in bounds.values())
        rows.append(dict(edge=repr(e),source_type=names[i],target_type=names[j],expected=e in original,
                         distance_A=d,MEFIR_max_A=float(r),margin_at_020_A=bounds["0.2"],
                         at_relative_boundary=low and high,persistence=count/len(TOLS),
                         state=("stable_present" if count==len(TOLS) else "stable_absent" if not count else "sensitive"),
                         present_by_tol=json.dumps({str(t):e in x for t,x in zip(TOLS,current,strict=True)}),
                         margin_by_tol=json.dumps(bounds)))
    return result,gs,rows


class SoftAdjacency:
    def __init__(self,s,expected,coefficient):
        radii,candidates=scales(s)
        self.target=sorted(set(edge_key(*e) for e in expected.edges))
        near=[]
        target_set=set(self.target)
        for e,d in candidates.items():
            if e in target_set:
                continue
            i,j,_=e
            r=max(radii[i],radii[j])
            low,high=threshold(r,.30),threshold(r,.10)
            width=max((high-low)/4.,.03)
            if low-width<=d<=high+width:
                near.append((abs(d-threshold(r,.20)),e))
        self.nonedge=[e for _,e in sorted(near)[:max(2,2*len(self.target))]]
        self.coefficient=coefficient
        self.blocks=[self.block(edges,radii,wanted) for edges,wanted in ((self.target,True),(self.nonedge,False)) if edges]

    @staticmethod
    def block(edges,radii,wanted):
        i,j,n=map(np.array,zip(*edges,strict=True))
        r=np.maximum(radii[i],radii[j])
        low,mid,high=(r*(1-math.log(t))**(1/6) for t in (.30,.20,.10))
        boundary=.5*(mid+(low if wanted else high))
        return i,j,n,boundary,np.maximum((high-low)/4.,.03),wanted

    def __call__(self,coords,lattice):
        sum_=0.
        for i,j,n,boundary,width,wanted in self.blocks:
            d=np.linalg.norm((coords[j]-coords[i]+n)@lattice,axis=1)
            weight=expit((boundary-d)/width)
            sum_+=float(np.mean((1.-weight)**2) if wanted else .5*np.mean(weight**2))
        return self.coefficient*sum_


def original_controls():
    rows=json.loads((PARENT / "p15_20261120/results/p15/checker_control_manifest.json").read_text())
    data=json.loads((PARENT / "upstream/MatterGPT/0_dataset/cifs_filtered.json").read_text())
    for row in rows:
        yield row,Structure.from_str(data[row["reference_index"]]["cif"],fmt="cif")


def calibrate():
    rows=[]
    for row,s in original_controls():
        expected=parse_text(row["SLICES"])
        radii,near=scales(s)
        old=graph(s,.20)
        correct,fresh,generic,generic_geometry=invariance_control(s,old,include_search=True)
        mismatches={}
        for tol in TOLS:
            proposed={edge for edge,d in near.items() if d<CUTOFF and
                      d<threshold(max(radii[edge[0]],radii[edge[1]]),tol)}
            actual=set(graph(s,tol).edges)
            mismatches[str(tol)]=len(actual^proposed)
        rows.append(dict(candidate_id=row["candidate_id"],reference_index=row["reference_index"],n_sites=len(s),
                         formula=s.composition.reduced_formula,periodic_equivalence=correct,geometry_transform_equivalence=fresh,
                         generic_graph_search=generic,generic_geometry_search=generic_geometry,
                         native_formula_check=json.dumps(mismatches),native_formula_mismatches=sum(mismatches.values()),
                         reconstruction_input_relation=equivalent(expected,old),
                         MEFIR_min_A=float(radii.min()),MEFIR_max_A=float(radii.max()),
                         width_pilot_min_A=max((threshold(float(radii.min()),.10)-threshold(float(radii.min()),.30))/4.,.03),
                         width_pilot_max_A=max((threshold(float(radii.max()),.10)-threshold(float(radii.max()),.30))/4.,.03),
                         min_distance_A=min(near.values())))
    assert len(rows)==20
    write_csv(OUT / "cif_control_calibration.csv",rows)
    strict_json(OUT / "adjacency_calibration.json",dict(N=20,formula_mismatch_count=sum(r["native_formula_mismatches"] for r in rows),
                pure_representation_pass=sum(r["periodic_equivalence"]=="EQUIVALENT" for r in rows),
                generic_graph_search_inconclusive=sum(r["generic_graph_search"].startswith("INCONCLUSIVE") for r in rows),
                generic_geometry_search_inconclusive=sum(r["generic_geometry_search"].startswith("INCONCLUSIVE") for r in rows),
                recomputed_representation_pass=sum(r["geometry_transform_equivalence"]=="EQUIVALENT" for r in rows)))
    return rows


def main():
    controls=calibrate()
    edges,summary=[],[]
    for row,record,stages in read_snapshots():
        expected=parse_text(row["text"])
        previous=None
        for phase in ("S0","S1","S2","S3"):
            s=stages[phase]
            base=dict(candidate_id=row["candidate_id"],group=row["group"],stage=phase,target_system=row["target_system"])
            try:
                result,gs,edge_data=summarize(s,expected,True)
                anchor=gs[TOLS.index(.20)]
                same_geometry=[equivalent(anchor,g) for g in gs]
                same_tol=equivalent(previous,anchor) if previous is not None else None
                previous=anchor
                summary.append(dict(**base,status="PASS",fixed_geometry_vs_020=json.dumps(same_geometry),
                                    preceding_stage_same_tol=same_tol,**result))
                edges.extend({**base,**r} for r in edge_data)
            except Exception as exc:
                summary.append(dict(**base,status="FAIL",error=f"{type(exc).__name__}: {exc}"))
                previous=None
    write_csv(OUT / "edge_persistence.csv",edges)
    write_csv(OUT / "adjacency_sensitivity.csv",summary)
    print("original CIF controls, stages, calibrated distance margin rows",len(controls),len(summary),len(edges),flush=True)


if __name__=="__main__":
    main()
