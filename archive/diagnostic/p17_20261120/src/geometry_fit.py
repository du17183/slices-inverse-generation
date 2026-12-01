"""Matched native GFN-FF fitting with reduced metric and site-orbit coordinates."""
from contextlib import contextmanager
from dataclasses import dataclass
import csv
import hashlib
import json
import time
import traceback
import warnings
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment
from slices import core
from slices.core import SLICES

from adjacency import SoftAdjacency, summarize
from geometry_common import OUT, TOLERANCES, detect, gram, nearest_metric, read_snapshots, revised, strict_json, write_csv
from periodic_graph_validator import parse_text
from physical_diagnostics import physical


class FitBoundary(BaseException):
    """Stop just before the pinned solver, or at the original no-cocycle exit."""


@dataclass
class NativeFit:
    decoder: SLICES
    objective: object
    start: np.ndarray
    kwargs: dict

    @property
    def args(self):
        return self.kwargs["args"]

    @property
    def system_args(self):
        a=self.args
        return (a[0],a[1]-1,a[-2],a[-1])

    def converter(self,x):
        return SLICES.convert_params(x,*self.system_args)

    def coordinates(self,c):
        a=self.args
        periodic=np.vstack((a[5],c)) if c is not None else a[5]
        arcs=a[6] @ periodic
        return self.decoder.get_coordinates(arcs,a[7],a[8],a[9])

    def structure(self,g,c):
        return revised(g,self.decoder.atom_symbols,self.coordinates(c))


def capture(identity, archived):
    decoder=SLICES(relax_model="none")
    decoder.from_SLICES(identity["text"],4,fix_duplicate_edge=True)
    observed=[]
    args={}
    old_structure,old_minimize=core.Structure,core.fmin_l_bfgs_b

    def structure(*a,**kw):
        s=old_structure(*a,**kw)
        observed.append(s)
        return s

    def minimum(f,x,**kw):
        args.update(objective=f,start=x,kwargs=kw)
        raise FitBoundary

    def relax(*_a,**_kw):
        raise FitBoundary

    core.Structure,core.fmin_l_bfgs_b=structure,minimum
    decoder.relax=decoder.relax_large_cell1=decoder.relax_large_cell2=relax
    try:
        try:
            decoder.to_structures()
        except FitBoundary:
            pass
    finally:
        core.Structure,core.fmin_l_bfgs_b=old_structure,old_minimize
    if not observed or not arrays_close(observed[0],archived):
        raise ValueError("native prefit S0 does not match archived lattice and coordinates")
    return NativeFit(decoder,**args) if args else None


def arrays_close(a,b,tol=2e-6):
    return (tuple(a.species)==tuple(b.species) and
            np.allclose(a.lattice.matrix,b.lattice.matrix,atol=tol,rtol=0) and
            np.allclose(a.frac_coords,b.frac_coords,atol=tol,rtol=0))


def orbit_inputs(s,target,encoded):
    for tol in TOLERANCES:
        try:
            analyzer=SpacegroupAnalyzer(s,symprec=tol)
            ds=analyzer.get_symmetry_dataset()
            if encoded and ds is not None and int(ds.number)==encoded and encoded>1 and analyzer.get_crystal_system()==target:
                return ds,tol
        except Exception:
            continue
    return None,None


def orbit_constraints(fit,s,ds,c0):
    dimensions=c0.size
    x=np.asarray(s.frac_coords)
    c0=c0.ravel()
    x0=fit.coordinates(np.zeros_like(c0).reshape(-1,3))
    map_site=np.column_stack([
        (fit.coordinates(np.eye(dimensions)[k].reshape(-1,3))-x0).ravel()
        for k in range(dimensions)]).reshape(len(x),3,dimensions)
    names=np.array([str(y) for y in s.species])
    hard=[]
    values=[]
    for rot,translation in zip(ds.rotations,ds.translations,strict=True):
        moved=x@rot.T+translation
        cost=s.lattice.get_all_distances(moved,x)
        cost[names[:,None]!=names[None,:]]=1e9
        index,assignment=linear_sum_assignment(cost)
        if not np.array_equal(index,np.arange(len(x))) or max(cost[index,assignment])>.35:
            raise ValueError("symmetry operations lack a bijective species-preserving site assignment")
        delta=moved-x[assignment]
        shift=np.rint(delta)
        hard.append((map_site[assignment]-np.einsum("ij,njk->nik",rot,map_site)).reshape(-1,dimensions))
        rhs=x0@rot.T+translation-shift-x0[assignment]
        values.append(rhs.ravel())
    a=np.vstack(hard)
    b=np.concatenate(values)
    correction=np.linalg.lstsq(a,b-a@c0,rcond=1e-10)[0]
    projected=c0+correction
    if np.max(np.abs(a@projected-b))>2e-7 or (np.abs(projected)>.45+1e-9).any():
        raise ValueError("no exact site-orbit projection in the native coordinate box")
    kernel=null_space(a,rcond=1e-10)
    if kernel.shape[1]:
        slack=np.minimum(.45-projected,projected+.45)
        row_gain=np.abs(kernel).sum(axis=1)
        valid=row_gain>1e-10
        rho=max(0.,float(np.min(slack[valid]/row_gain[valid]))) if valid.any() else 0.
        kernel=kernel*rho
        kernel=kernel[:,np.linalg.norm(kernel,axis=0)>1e-10]
    return projected,kernel, float(max(abs(correction),default=0.))


def orthonormal(frames):
    _,singular,vt=np.linalg.svd(np.asarray(frames).reshape(-1,9),full_matrices=False)
    return vt[singular>1e-8,:].reshape(-1,3,3)


def make_reduced(fit,s,target,encoded,with_sites):
    c0=fit.converter(fit.start)[1]
    if c0 is None:
        raise ValueError("native embedding has no cocycle variables")
    ds,tol=orbit_inputs(s,target,encoded)
    g=gram(s)
    delta=0.
    if with_sites:
        if ds is None:
            raise ValueError("encoded nontrivial space group has no verified S0 operations")
        rot=ds.rotations
        measure=lambda f:np.mean(np.swapaxes(rot,1,2) @ f @ rot,axis=0)
        g0=measure(g)
        frames=orthonormal([measure(f) for f in nearest_metric(g,"triclinic")[3]])
        v,K,delta=orbit_constraints(fit,s,ds,c0)
        size=K.shape[1]
        def c_map(z):
            return (v+K@z).reshape(-1,3)
        cstart=[0.]*size
        cbounds=[(-1.,1.)]*size
        setting=f"verified S0 group {encoded} at {tol:.2f} Å"
    else:
        _,setting,g0,bases,*_=nearest_metric(g,target,ds.transformation_matrix if ds is not None else None)
        frames=orthonormal(bases)
        def c_map(z):
            return z.reshape(-1,3)
        cstart=np.clip(c0.ravel(),-.45,.45).tolist()
        cbounds=[(-.45,.45)]*c0.size
    n=len(frames)
    steps=.40*float(np.linalg.eigvalsh(g0).min())/np.sqrt(n)
    def convert(z):
        gx=g0+np.einsum("i,ijk->jk",z[:n],frames)*steps
        return gx,c_map(z[n:])
    return convert,np.array([0.]*n+cstart),[(-1.,1.)]*n+cbounds,setting,delta


def make_reprojected(fit,s,target,encoded):
    converter,starting,_,scope,_=make_reduced(fit,s,target,encoded,False)
    g,c=converter(starting)
    try:
        joint,joint_x,_,scope,_=make_reduced(fit,s,target,encoded,True)
        g,c=joint(joint_x)
        projection="metric_and_sites"
    except ValueError:
        projection="metric_only"
    # Restart the original element-wise length and cocycle rule with the
    # projected Gram as its reference. The original fixed-angle rule remains.
    diagonal=g.diagonal()
    equality=np.isclose(diagonal[:,None],diagonal[None,:],atol=1e-9,rtol=0)
    lattice_type=1 if equality.all() else (23 if equality[0,1] else 22 if equality[0,2] else 21 if equality[1,2] else 3)
    start,bounds=fit.decoder.initialize_x_bounds(3, c, g, lattice_type, delta_theta=.005, delta_x=.45,
                                                  lattice_expand=1.25, lattice_shrink=1.)
    convert=lambda z:SLICES.convert_params(z,3,len(c),lattice_type,g)
    return convert,start,bounds,scope,projection


@contextmanager
def use_conversion(fit,converter):
    fit.decoder.convert_params=lambda z,*_:converter(z)
    try:
        yield
    finally:
        del fit.decoder.convert_params


def optimize(fit,converter,start,bounds,soft=None):
    kwargs={**fit.kwargs,"bounds":bounds}
    native=fit.objective
    with use_conversion(fit,converter):
        def objective(x,*args):
            value=native(x,*args)
            if soft is not None:
                g,c=converter(x)
                value+=soft(fit.coordinates(c),np.linalg.cholesky(g))
            return value
        begin=time.monotonic()
        initial=float(objective(start,*fit.args))
        if not np.isfinite(initial):
            raise ValueError("nonfinite initial fit objective")
        x,f,trace=core.fmin_l_bfgs_b(objective,start,**kwargs)
        if not np.isfinite(f) or not np.isfinite(x).all():
            raise ValueError("nonfinite optimizer endpoint")
        g,c=converter(x)
        final=fit.structure(g,c)
        original_value=float(native(x,*fit.args))
        if not np.isfinite(original_value):
            raise ValueError("nonfinite original objective on the candidate endpoint")
    return final,dict(objective_initial=initial,objective_best=float(f),base_objective_endpoint=original_value,
                      iterations=int(trace["nit"]),objective_calls=int(trace["funcalls"]),
                      convergence=(trace["warnflag"]==0),stop_reason=str(trace["task"]),
                      fit_seconds=time.monotonic()-begin)


def outcome(s,identity,expected,**data):
    target=identity["target_system"]
    group=expected.space_group
    observations=[detect(s,tol) for tol in TOLERANCES]
    primary=observations[0]
    predicted=[x["system"] for x in observations]
    extra=physical(s,large=True)
    topology=summarize(s,expected)
    return dict(**data, status="PASS",geom_system=primary["system"],geometry_group=primary["group"],
                **{"system_match":None if primary["system"] is None else primary["system"]==target,
                   "encoded_group_match":None if primary["group"] is None or group is None else primary["group"]==group,
                   "space_group_by_symprec":json.dumps([x["group"] for x in observations]),
                   "system_by_symprec":json.dumps(predicted),
                   "exact070_topology":topology["exact_fraction"]>=.70},
                **{k:json.dumps(v) if isinstance(v,dict) else v for k,v in topology.items()}, **extra)


def choose():
    with (OUT / "symmetry_swaps.csv").open() as file:
        by_id={r["candidate_id"]:r for r in csv.DictReader(file) if r["tolerance_A"]=="0.01"}
    items=list(read_snapshots())
    selected=[]
    for is_control,n in ((False,12),(True,8)):
        candidates=[(r,d,s) for r,d,s in items if (r["group"]=="CIF")==is_control]
        candidates.sort(key=lambda x:hashlib.sha256(("p17-pilot-v1:"+x[0]["candidate_id"]).encode()).hexdigest())
        bins=defaultdict(deque)
        dd=lambda row:by_id[row["candidate_id"]]
        must=[r for r in candidates if (dd(r[0])["before_hit"],dd(r[0])["after_hit"])==("True","False")]
        other=[r for r in candidates if r not in must]
        for row,d,s in other:
            old=dd(row)
            bins[(old["before_hit"],old["after_hit"],row["target_system"],len(s["S0"])>10)].append((row,d,s))
        chosen=must.copy()
        while len(chosen)<n:
            for key in sorted(bins):
                if len(chosen)<n and bins[key]:
                    chosen.append(bins[key].popleft())
        assert len(chosen)==n
        selected+=chosen
    strict_json(OUT / "geometry_pilot_manifest.json",[r for r,_,_ in selected])
    return selected


def work(task):
    which,identity,stages,qualified=task
    cid=identity["candidate_id"]
    base=dict(candidate_id=cid,group=identity["group"],target_system=identity["target_system"])
    expected=parse_text(identity["text"])
    target,group=identity["target_system"],expected.space_group
    s0=stages["S0"]
    arms={"C":("G0","G1","G2","G3"),"E":("T2","T3"),"G3_repair":("G3",)}[which]
    rows=[]
    if not qualified:
        return [dict(**base,arm=arm,status="UNAVAILABLE_BASELINE",reason="G0 native replay unavailable") for arm in arms]
    path=OUT/f"{which}_structures"/cid
    path.mkdir()
    try:
        fit=capture(identity,s0)
        if fit is not None and which=="E":
            value=float(fit.objective(fit.start,*fit.args))
            if not np.isfinite(value):
                raise ValueError("nonfinite archived-start objective for topology loss scaling")
            coefficient=max(.01,.1*abs(value))
            soft=SoftAdjacency(s0,expected,coefficient)
            strict_json(path/"soft_edges.json",dict(target=soft.target,nonedge=soft.nonedge,coefficient=soft.coefficient))
        else:
            soft=None
    except Exception as exc:
        return [dict(**base,arm=arm,status="FAIL_CAPTURE",error=str(exc),traceback=traceback.format_exc()) for arm in arms]
    native_ok=True
    for arm in arms:
        data=dict(**base,arm=arm,encoded_group=group)
        try:
            if not native_ok:
                raise ValueError("same-structure native fit gate failed")
            if fit is None:
                if arm!="G0":
                    rows.append(dict(**data,status="UNAVAILABLE_NATIVE_NO_FIT",reason="no native cocycle fit; no comparable budget"))
                    continue
                final=stages["S1"]
                data.update(optimization_scope="native_skip",iterations=0,objective_calls=0,convergence=None,stop_reason="no cocycle fit")
            else:
                if arm in ("G0","T2"):
                    convert,start,bounds=fit.converter,fit.start,fit.kwargs["bounds"]
                    data.update(optimization_scope="native_lattice_and_cocycle")
                elif arm in ("G1","G2","T3"):
                    try:
                        convert,start,bounds,setting,change=make_reduced(fit,s0,target,group,arm=="G2")
                    except ValueError as exc:
                        rows.append(dict(**data,status="UNAVAILABLE_CONSTRAINT",reason=str(exc)))
                        continue
                    data.update(optimization_scope=setting,site_initial_max_cocycle_change=change,n_variables=len(start))
                else:
                    convert,start,bounds,scope,projection=make_reprojected(fit,s0,target,group)
                    data.update(optimization_scope=scope,initial_projection=projection)
                final,stats=optimize(fit,convert,start,bounds,soft)
                data.update(stats)
            strict_json(path/(arm+".json"), final.as_dict())
            if arm=="G0" and not arrays_close(final,stages["S1"]):
                native_ok=False
                raise ValueError("G0 replay differs from archived S1 lattice/site arrays")
            rows.append(outcome(final,identity,expected,**data))
        except Exception as exc:
            if arm=="G0":
                native_ok=False
            rows.append(dict(**data,status="FAIL",error=f"{type(exc).__name__}: {exc}",
                             traceback=traceback.format_exc()))
    return rows


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("C","E","G3_repair"))
    stage=ap.parse_args().stage
    warnings.filterwarnings("ignore")
    if stage=="C":
        selected=choose()
        eligible={row["candidate_id"] for row,_d,_s in selected}
    else:
        if stage=="E":
            controls=json.loads((OUT/"adjacency_calibration.json").read_text())
            if any((controls["formula_mismatch_count"],controls["pure_representation_pass"]!=20,controls["recomputed_representation_pass"]!=20)):
                raise RuntimeError(f"periodic calibration gate failed: {controls}")
        manifest=json.loads((OUT/"geometry_pilot_manifest.json").read_text())
        keys={x["candidate_id"] for x in manifest}
        selected=[(x,d,s) for x,d,s in read_snapshots() if x["candidate_id"] in keys]
        with (OUT/"symmetry_fitting_ablation.csv").open() as file:
            eligible={r["candidate_id"] for r in csv.DictReader(file) if r["arm"]=="G0" and r["status"]=="PASS"}
    (OUT / f"{stage}_structures").mkdir()
    data=[]
    with ProcessPoolExecutor(max_workers=6) as pool,(OUT/f"{stage}_optimization_progress.jsonl").open("x",buffering=1) as f:
        tasks=[(stage,row,stages,row["candidate_id"] in eligible) for row,_d,stages in selected]
        for batch in pool.map(work,tasks):
            for r in batch:
                f.write(json.dumps(r,allow_nan=False)+"\n")
            data.extend(batch)
            print(batch[0]["candidate_id"],[(r["arm"],r["status"]) for r in batch],flush=True)
    if stage=="E":
        with (OUT/"symmetry_fitting_ablation.csv").open() as file:
            source=[{**r,"arm":"T"+r["arm"][1],"reused_from":r["arm"]} for r in csv.DictReader(file) if r["arm"] in ("G0","G1")]
        data=sorted(source+data,key=lambda r:(r["candidate_id"],r["arm"]))
    output={"C":"symmetry_fitting_ablation.csv","E":"topology_refinement_ablation.csv","G3_repair":"G3_repair_ablation.csv"}
    write_csv(OUT / output[stage],data)
    print(Counter((r["arm"],r["status"]) for r in data),flush=True)


if __name__=="__main__":
    main()
