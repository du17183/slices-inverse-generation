"""Start native fitting from a verified crystal orbit and compare control arms."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import time
import traceback
import warnings

import numpy as np
from pymatgen.core import Structure
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from slices import core
from slices.core import SLICES

from geometry_common import gram, nearest_metric, revised
from geometry_fit import make_reduced, orbit_inputs, use_conversion
from periodic_graph_validator import parse_text

from p18_common import OUT, load_manifest, pilot_order, put, simple_summary, store_csv, summary
from prepare_dataset import restore

ARMS=("B0","B1","BX","B2","B3","BH")
SCHEDULES={"B3_early":(.20,.10,0.),"B3_late":(0.,.10,.20)}


@dataclass
class Orbit:
    rotations: np.ndarray
    translations: np.ndarray
    permutations: np.ndarray
    shifts: np.ndarray
    wyckoff: list
    equivalents: list
    tol: float
    number: int

    def matrix_projection(self,g):
        return np.mean(np.swapaxes(self.rotations,1,2) @ g @ self.rotations,axis=0)

    def residual(self,coords):
        return (coords[self.permutations]-
                np.einsum("sij,nj->sni",self.rotations,coords)-
                self.translations[:,None,:] + self.shifts)


def detect_orbit(s,system,encoded):
    ds,tol=orbit_inputs(s,system,encoded)
    if ds is None:
        return None,"no eligible nontrivial encoded SG reproduced on S0"
    coords=np.asarray(s.frac_coords)
    species=np.array([str(x) for x in s.species])
    point=Structure(s.lattice,["He"],[[0.,0.,0.]])
    d=point.get_neighbor_list(10.)[3]
    shortest=float(min(d)) if len(d) else 10.
    perms=[]
    shifts=[]
    for rotation,translation in zip(ds.rotations,ds.translations,strict=True):
        moved=coords@rotation.T+translation
        costs=s.lattice.get_all_distances(moved,coords)
        costs[species[:,None]!=species[None,:]]=1e8
        row,col=linear_sum_assignment(costs)
        chosen=costs[row,col]
        if chosen.max()>.35:
            return None,"species-preserving operation has >0.35 Å matching displacement"
        alternatives=costs.copy()
        alternatives[row,col]=np.inf
        if np.any(alternatives.min(axis=1)-chosen<.05):
            return None,"ambiguous distinct site assignment"
        if shortest-2.*chosen.max()<.05:
            return None,"ambiguous periodic image assignment"
        delta=moved-coords[col]
        shift=np.rint(delta)
        lengths=np.linalg.norm((delta-shift)@s.lattice.matrix,axis=1)
        if not np.allclose(lengths,chosen,rtol=0,atol=2e-7):
            shift=np.array([s.lattice.get_distance_and_image(moved[i],coords[col[i]])[1]
                            for i in range(len(coords))])
            # pymatgen translates the second positional argument to the chosen image.
            if not np.allclose(np.linalg.norm((delta-shift)@s.lattice.matrix,axis=1),chosen,atol=2e-7,rtol=0):
                return None,"periodic image convention could not be independently matched"
        perms.append(col)
        shifts.append(shift)
    equiv=list(map(int,ds.equivalent_atoms))
    if any(species[i]!=species[e] for i,e in enumerate(equiv)):
        return None,"spglib equivalent-atoms assignments mixed species"
    return Orbit(ds.rotations,ds.translations,np.asarray(perms),np.asarray(shifts),
                 list(ds.wyckoffs),equiv,tol,int(ds.number)),None


def project_cocycle(fit,s,orbit,raw,c0):
    dimension=c0.size
    parts=c0.shape
    zero=fit.coordinates(np.zeros(parts))
    jac=np.stack([fit.coordinates(np.eye(dimension)[i].reshape(parts))-zero
                  for i in range(dimension)],axis=-1)
    ops=len(orbit.rotations)
    A=(jac[orbit.permutations]-np.einsum("sij,njk->snik",orbit.rotations,jac)).reshape(-1,dimension)
    rhs=-orbit.residual(zero).ravel()
    matrix=np.asarray(s.lattice.matrix)
    site=np.einsum("ab,nbk->nak",matrix.T,jac).reshape(-1,dimension)
    edge_i=np.array([i for i,j,n in raw.edges])
    edge_j=np.array([j for i,j,n in raw.edges])
    diff=np.einsum("ab,nbk->nak",matrix.T,jac[edge_j]-jac[edge_i]).reshape(-1,dimension)
    Q=site.T@site/len(s)+.5*(diff.T@diff)/len(raw.edges)+1e-8*np.eye(dimension)
    inverse=solve_triangular(np.linalg.cholesky(Q).T,np.eye(dimension))
    discrepancy=EMAIL_REDACTED()
    delta=EMAIL_REDACTED(A@inverse,discrepancy,rcond=1e-10)[0]
    c=(c0.ravel()+delta).reshape(parts)
    residual=float(np.max(np.abs(orbit.residual(fit.coordinates(c)))))
    if residual>2e-7:
        raise ValueError(f"orbit residual {residual:g} exceeds exact tolerance")
    if np.max(np.abs(c))>.45+1e-9:
        raise ValueError("exact orbit falls outside native cocycle box")
    return c,residual,float(np.sqrt(max(0.,delta@Q@delta)))


def native_restart(fit,g,c):
    d=g.diagonal()
    ex=d[:,None]==d[None,:]
    case=1 if ex.all() else (23 if ex[0,1] else 22 if ex[0,2] else 21 if ex[1,2] else 3)
    start,bounds=fit.decoder.initialize_x_bounds(3,c,g,case,delta_theta=.005,delta_x=.45,
                                                lattice_expand=1.25,lattice_shrink=1.)
    return lambda x:SLICES.convert_params(x,3,len(c),case,g),start,bounds


def symmetry_soft(fit,orbit,s):
    length=(s.volume/len(s))**(1/3)
    def loss(g,c):
        dist=orbit.residual(fit.coordinates(c))@np.linalg.cholesky(g)
        orbit_loss=float(np.mean(np.sum(dist**2,axis=-1)))/(length**2)
        lattice_loss=float(np.linalg.norm(g-orbit.matrix_projection(g))**2/(np.linalg.norm(g)**2))
        return lattice_loss+orbit_loss
    return loss


def solve(fit,convert,start,bounds,additional=None,schedule=(0.,)):
    x=np.asarray(start).copy()
    common={**fit.kwargs,"bounds":bounds}
    total_calls=0
    total_steps=0
    while_info=[]
    begun=time.monotonic()
    with use_conversion(fit,convert):
        for factor in schedule:
            def objective(x,*args):
                value=fit.objective(x,*args)
                if factor and additional is not None:
                    value+=factor*additional(*convert(x))
                return value
            kw={**common,"maxfun":common["maxfun"]//len(schedule),
                "maxiter":common["maxiter"]//len(schedule)}
            x,f,res=core.fmin_l_bfgs_b(objective,x,**kw)
            if not np.isfinite(x).all() or not np.isfinite(f):
                raise ValueError("nonfinite solver endpoint")
            total_calls+=res["funcalls"]
            total_steps+=res["nit"]
            while_info.append(dict(weight=factor,nfev=res["funcalls"],steps=res["nit"],
                                   stop=str(res["task"]),converged=res["warnflag"]==0))
        g,c=convert(x)
        final=fit.structure(g,c)
        native_end=float(fit.objective(x,*fit.args))
        if not np.isfinite(native_end):
            raise ValueError("nonfinite native objective")
    return final,dict(objective_calls=total_calls,iterations=total_steps,convergence=while_info[-1]["converged"],
                      stop_reason=while_info[-1]["stop"],fit_seconds=time.monotonic()-begun,segments=while_info,
                      native_objective_endpoint=native_end)


def baseline_stat(row):
    rec=row.get("archive_native_fit_status",{})
    old=row.get("receipt",{})
    converged=rec.get("convergence",old.get("fit_converged"))
    if isinstance(converged,str):
        converged=converged=="True"
    return dict(iterations=rec.get("iterations",old.get("fit_steps")),
                convergence=converged,fit_seconds=rec.get("fit_seconds",(old.get("timings") or {}).get("geometric_fit")),
                stop_reason=rec.get("stop_reason",old.get("fit_task")),
                objective_calls=rec.get("objective_calls"))


def identity(row):
    return {k:row[k] for k in ("candidate_id","source","subset","target_system","encoded_sg")}


def baseline(row,data):
    return dict(**identity(row),arm="B0",status="REUSED",initial=data["s0"],final=data["native_s1"],
                **baseline_stat(row))


def run(row,stage="B"):
    name=row["candidate_id"]
    base=identity(row)
    raw=parse_text(row["text"])
    target=row["target_system"]
    dest=OUT/("orbit_endpoints" if stage=="B" else "orbit_schedule_endpoints")/name
    dest.mkdir()
    branches=ARMS if stage=="B" else tuple(SCHEDULES)
    orbit_log={**base,"status":"INCONCLUSIVE"}
    try:
        s0,s1,fit,archive=restore(row)
        data=[baseline(row,archive)] if stage=="B" else []
    except Exception as exc:
        return orbit_log|{"reason":str(exc)}, [dict(**base,arm=k,status="FAIL_ARCHIVE",error=str(exc)) for k in branches]
    args=None
    if fit is not None:
        G=gram(s0)
        _,c0=fit.converter(fit.start)
        try:
            orbit,reason=detect_orbit(s0,target,raw.space_group)
            orbit_log["reason"]=reason
            if orbit is not None:
                orbit_log.update(observed_sg=orbit.number,tolerance_A=orbit.tol,
                                 operations=len(orbit.rotations),n_orbits=len(set(orbit.equivalents)),
                                 wyckoff=orbit.wyckoff,site_to_orbit=orbit.equivalents)
                c,residual,displacement=project_cocycle(fit,s0,orbit,raw,c0)
                gp=orbit.matrix_projection(G)
                initial=fit.structure(gp,c)
                check=simple_summary(initial,raw,target)
                if check["severe_geometry"] or check["space_group_0.01"]!=raw.space_group:
                    raise ValueError("projected geometry violates strict SG identity or geometry guard")
                orbit_log.update(status="PASS",constraint_residual=residual,displacement_weighted_A=displacement,reason=None)
                put(dest/"verified_operations.json",dict(rotations=orbit.rotations,translations=orbit.translations,
                     permutations=orbit.permutations,periodic_shifts=orbit.shifts,wyckoff=orbit.wyckoff,
                     equivalent_atoms=orbit.equivalents))
                put(dest/"B2_S0.json",initial.as_dict())
                args=(orbit,c,gp)
        except Exception as exc:
            orbit_log.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
    else:
        orbit_log["reason"]="native path has no cocycle optimization"
    for arm in branches:
        if arm=="B0":
            continue
        if fit is None or (arm!="B1" and args is None):
            data.append(dict(**base,arm=arm,status="FALLBACK_B0",reason=orbit_log.get("reason") or "no qualified orbit"))
            continue
        try:
            if arm=="B1":
                _,method,g,*_=nearest_metric(G,target)
                c=c0.copy()
                convert,x,bounds=native_restart(fit,g,c)
            elif arm=="BH":
                convert,x,bounds,method,_=make_reduced(fit,s0,target,raw.space_group,True)
            else:
                orbit,c,g=args
                if arm=="BX":
                    g=G
                convert,x,bounds=native_restart(fit,g,c)
                method="verified orbit initialization only" if arm in ("BX","B2") else "verified orbit and soft penalty"
            start_struct=fit.structure(*convert(x))
            if arm=="BH":
                start_struct=fit.structure(args[2],args[1])
            scale=max(.01,abs(float(fit.objective(fit.start,*fit.args))))
            penalty=None
            schedule=(0.,)
            if arm=="B3" or arm in SCHEDULES:
                loss=symmetry_soft(fit,args[0],start_struct)
                penalty=lambda g,c:scale*loss(g,c)
                schedule=SCHEDULES.get(arm,(.10,))
            final,performance=solve(fit,convert,x,bounds,penalty,schedule)
            put(dest/(arm+"_S0.json"),start_struct.as_dict()) if arm!="B2" else None
            put(dest/(arm+"_S1.json"),final.as_dict())
            si=summary(start_struct,raw,target)
            sf=summary(final,raw,target)
            data.append(dict(**base,arm=arm,status="PASS",initial=si,final=sf,mechanism=method,**performance))
        except Exception as exc:
            data.append(dict(**base,arm=arm,status="FAIL",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc()))
    return orbit_log,data


def schedule_worker(row):
    return run(row,"schedule")


def flatten(rows):
    result=[]
    for row in rows:
        data={k:v for k,v in row.items() if k not in ("initial","final")}
        for stage,key in (("initial","S0_"),("final","S1_")):
            data.update((key+k,v) for k,v in row.get(stage,{}).items())
        result.append(data)
    return result


def main():
    warnings.filterwarnings("ignore")
    rows=load_manifest()
    (OUT/"orbit_endpoints").mkdir()
    results=[]
    orbits=[]
    groups=pilot_order(rows)
    put(OUT/"B_engineering_pilot_ids.json",[r["candidate_id"] for r in groups[0]])
    with ProcessPoolExecutor(max_workers=10) as pool,(OUT/"B_progress.jsonl").open("x",buffering=1) as f:
        for i,group in enumerate(groups):
            pilot=[]
            for o,records in pool.map(run,group):
                orbits.append(o)
                pilot.extend(records)
                results.extend(records)
                f.write(json.dumps([o,records],allow_nan=False)+"\n")
                print(len(orbits),o["candidate_id"],o["status"],Counter(r["status"] for r in records),flush=True)
            if i==0:
                assert len(pilot)==12*len(ARMS)
                assert all(r["status"]=="REUSED" for r in pilot if r["arm"]=="B0")
                assert any(r["status"]=="PASS" for r in pilot if r["arm"]=="B1")
    (OUT/"orbit_schedule_endpoints").mkdir()
    qualified={r["candidate_id"] for r in orbits if r["status"]=="PASS"}
    chosen=[row for row in rows if row["candidate_id"] in qualified][:12]
    put(OUT/"soft_schedule_pilot_ids.json",[r["candidate_id"] for r in chosen])
    with ProcessPoolExecutor(max_workers=6) as pool:
        for _,records in pool.map(schedule_worker,chosen):
            results.extend(records)
    put(OUT/"orbit_results.json",results)
    store_csv(OUT/"orbit_assignment.csv",orbits)
    store_csv(OUT/"symmetry_initialization_ablation.csv",flatten(results))
    stages=[]
    for r in results:
        for phase,key in (("S0","initial"),("S1","final")):
            stages.append({**{k:r[k] for k in ("candidate_id","source","subset","target_system","arm","status")},
                           "stage":phase,**r.get(key,{})})
    store_csv(OUT/"symmetry_stage_metrics.csv",stages)


if __name__=="__main__":
    main()
