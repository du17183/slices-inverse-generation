"""Projected L-BFGS, periodic geometry tests and endpoint saddle certification."""
from collections import Counter
from itertools import product
import time

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from pymatgen.core import Lattice
from pymatgen.util.coord import pbc_shortest_vectors
from scipy.optimize import fmin_l_bfgs_b

from p7_common import projected_gradient, segment_crosses_quadratic, short_image

EPS=np.finfo(float).eps


class GeometryGuard:
    def __init__(self,ctx,limits=None):
        self.ctx=ctx
        self.m=m=ctx.model
        self.limits=limits
        self.ar=np.triu_indices(m.n,1)
        radius=np.asarray([covalent_radii[atomic_numbers[a]] for a in ctx.elements])
        if np.any(~np.isfinite(radius)) or np.any(radius<=0):
            raise ValueError("no positive covalent radius for a required species")
        self.reference=radius[:,None]+radius
        self.target_refs={}
        for edge,l2 in zip(m.i[m.bond],m.target[m.bond]):
            if l2>0:
                u,v=map(int,ctx.edge_indices[edge])
                self.target_refs[u,v]=min(self.target_refs.get((u,v),np.inf),np.sqrt(l2))
                self.target_refs[v,u]=self.target_refs[u,v]
        for key,r in self.target_refs.items():
            self.reference[key]=r
        lower=ctx.lo[:m.k][m.groups]
        upper=ctx.hi[:m.k][m.groups]
        factor=np.linalg.eigvalsh(m.corr)[0]
        work_limit=80
        self.self_images=None
        if factor>0:
            cutoff=np.sqrt(min(upper)/(factor*min(lower)))
            if cutoff<work_limit and cutoff>0:
                # Avoid allocating large cubic grids for pathological inputs.
                integer=np.floor(cutoff+1e-10).astype(int)
                if (2*integer+1)**3<=10000:
                    vv=np.array(list(product(range(-integer,integer+1),repeat=3)))
                    lengths=np.sum(vv**2,axis=1)
                    self.self_images=vv[(lengths>0)&(lengths<=(cutoff+1e-10)**2)]
                    if not len(self.self_images):
                        self.self_images=None
        self.minimum_volume=float(max(0.,np.linalg.det(m.corr))*np.prod(lower))**0.5
        self.masks=ctx.edge_indices
        self.tolerance=1e-10

    def measure(self,x):
        m=self.m
        if not np.isfinite(x).all():
            raise ValueError("nonfinite x")
        if np.any(x<self.ctx.lo) or np.any(x>self.ctx.hi):
            raise ValueError("out of native bounds")
        d,z,metric=m.unpack(x)
        ev=np.linalg.eigvalsh(metric)
        if ev[0]<=64*EPS*max(1.,ev[-1]):
            raise ValueError("metric is numerically singular")
        a=m.c+m.t@z
        frac=m.s@a
        lattice=Lattice(np.linalg.cholesky(metric))
        if self.self_images is None:
            shortest_self,_=short_image(lattice)
        else:
            vv=self.self_images
            shortest_self=float(np.sqrt(np.einsum("ni,ij,nj->n",vv,metric,vv).min()))
        _,dsq=pbc_shortest_vectors(lattice,frac,frac,return_d2=True)
        ds=np.sqrt(np.maximum(dsq[self.ar],0.))
        ratio=min(np.min(ds/self.reference[self.ar],initial=np.inf),
                  np.min(shortest_self/np.diag(self.reference)))
        shortest=min(np.min(ds,initial=np.inf),shortest_self)
        dot=((a@metric)[m.i]*a[m.j]).sum(1)
        lens=np.sqrt(np.maximum(dot[m.bond],0.))
        aims=np.sqrt(np.maximum(m.target[m.bond],1e-10))
        bond=float(np.sqrt(np.mean(((lens-aims)/aims)**2)))
        if np.any(~m.bond):
            edge_l2=np.zeros(len(a))
            edge_l2[m.i[m.bond]]=m.target[m.bond]
            norm=np.sqrt(np.maximum(edge_l2[m.i[~m.bond]]*edge_l2[m.j[~m.bond]],1e-10))
            angle=float(np.sqrt(np.mean(((dot[~m.bond]-m.target[~m.bond])/norm)**2)))
        else:
            angle=0.
        volume=lattice.volume
        geom={"ratio":float(ratio),"d_min_A":float(shortest),"bond_norm":bond,
              "angle_norm":angle,"volume_A3":float(volume),"min_metric_eigen_A2":float(ev[0])}
        if not all(np.isfinite(xi) for xi in geom.values()) or volume<(1-1e-10)*self.minimum_volume:
            raise ValueError("invalid periodic geometry or volume")
        return geom

    def accepts(self,y,current):
        limits=self.limits
        if y["ratio"]+self.tolerance<min(limits["ratio_floor"],current["ratio"]):
            return "GEOM_CONTACT_REGRESSION"
        for name in ("bond_norm","angle_norm"):
            if y[name]>max(limits[name],current[name])+self.tolerance:
                return "GEOM_"+name.upper()
        return None

    def endpoint_valid(self,y):
        return (y["ratio"]+self.tolerance>=self.limits["ratio_floor"]
                and y["bond_norm"]<=self.limits["bond_norm"]+self.tolerance
                and y["angle_norm"]<=self.limits["angle_norm"]+self.tolerance)

    def pair_vectors(self,x):
        m=self.m
        return (m.pc+m.pt@x[m.k:].reshape(-1,3))@m.scaled

    def boundary(self,x,y):
        m=self.m
        if m.kb!=0:
            raise ValueError("benchmark only supports the native default covered repulsion=0")
        p,q=self.pair_vectors(x),self.pair_vectors(y)
        if np.any(segment_crosses_quadratic(p,q,m.cut)):
            return "LJ_HARD_JUMP"
        if np.any(segment_crosses_quadratic(p,q,np.full_like(m.cut,1e-8))):
            return "DISTANCE_FLOOR_KINK"
        return None


def two_loop(g,mem):
    if not mem:
        return -g
    q=g.copy()
    alphas=[]
    for s,y,rho in reversed(mem):
        v=rho*np.dot(s,q); alphas.append(v); q-=v*y
    s,y,_=mem[-1]
    r=(np.dot(s,y)/np.dot(y,y))*q
    for (s,y,rho),a in zip(mem,reversed(alphas)):
        r+=s*(a-rho*np.dot(y,r))
    return -r


def make_direction(g,x,lo,hi,mem):
    blocked=((x<=lo)&(g>0))|((x>=hi)&(g<0))
    gfree=np.where(blocked,0.,g)
    p=two_loop(gfree,mem)
    p[blocked]=0.
    max_projected=np.clip(x+p,lo,hi)-x
    if np.dot(g,max_projected)>=0:
        p=-gfree; mem.clear()
    return p


def counts_default():
    return Counter(f=0,g=0,armijo_reject=0,geometry_reject=0,hard_jump_reject=0,kink_restart=0,
                   gradient_fd_fallback=0,native_fallback=0,saddle_escape=0,saddle_checks=0)


def compact_trial(events, record, **payload):
    if record:
        events.append(payload)


def native_solve(ctx,kind,record=False):
    counts=counts_default()
    obj=[]; trace=[]
    def f(x):
        counts["f"]+=1
        if kind=="P6_ANALYTIC":
            v,g=ctx.model.analytic(x)
            counts["g"]+=1
            compact_trial(obj,record,call=counts["f"],x_norm=float(np.linalg.norm(x)),f=float(v))
            return v,g
        v=ctx.value(x)
        compact_trial(obj,record,call=counts["f"],x_norm=float(np.linalg.norm(x)),f=float(v))
        return v
    def cb(x):
        compact_trial(trace,record,x=x.tolist(),evaluations=counts["f"])
    kw=ctx.settings|{"approx_grad":kind=="NATIVE_FD","callback":cb if record else None}
    x,value,diag=fmin_l_bfgs_b(f,ctx.x0,**kw)
    assert diag["funcalls"]==counts["f"]
    if kind=="NATIVE_FD":
        n=ctx.x0.size
        assert counts["f"]%(n+1)==0 # observed SciPy branch for the unlocked native box here
        counts["g"]=counts["f"]//(n+1)
    return {"x":x,"value":float(value),"status":str(diag["task"]),"converged":diag["warnflag"]==0,
            "nit":int(diag["nit"]),"counts":dict(counts),"iterations":trace,"objective_calls":obj,
            "trials":[],"curvature":[],"fallback_reason":None,
            "solver_gradient_inf":float(np.linalg.norm(diag["grad"],ord=np.inf))}


def calculate_hessian(x,ctx,guard,fg,indices,base_h):
    width=(ctx.hi-ctx.lo)[indices]
    H=np.empty((len(indices),len(indices)))
    for j,i in enumerate(indices):
        dx=min(base_h*width[j],.25*(x[i]-ctx.lo[i]),.25*(ctx.hi[i]-x[i]))
        d=np.zeros_like(x); d[i]=dx
        if dx<=0 or guard.boundary(x,x+d) is not None or guard.boundary(x,x-d) is not None:
            return None
        _,g_plus=fg(x+d,"curvature_stencil")
        _,g_minus=fg(x-d,"curvature_stencil")
        H[:,j]=((g_plus-g_minus)[indices]/(2*dx))*width*width[j]
    return (H+H.T)/2


def saddle_probe(x,ctx,guard,fg,settings):
    widths=ctx.hi-ctx.lo
    scale=np.divide(x-ctx.lo,widths,out=np.zeros_like(x),where=widths>0)
    active_eps=32*EPS**.5
    i=np.flatnonzero((scale>active_eps)&(scale<1-active_eps))
    if not len(i):
        return {"status":"NO_FREE_VARIABLES"},None
    base_h=settings["step_fraction"]
    first=calculate_hessian(x,ctx,guard,fg,i,base_h)
    if first is None:
        return {"status":"STENCIL_CROSSES_BRANCH"},None
    lam0=np.linalg.eigvalsh(first)[0]
    floor=64*EPS*max(1.,np.linalg.norm(first,ord=2))
    if lam0>=-floor:
        return {"status":"NO_NEGATIVE_MODE_AT_H","lambda_min":float(lam0),"nfree":len(i)},None
    second=calculate_hessian(x,ctx,guard,fg,i,base_h/2)
    if second is None:
        return {"status":"STENCIL_CROSSES_BRANCH"},None
    vals,vecs=np.linalg.eigh(second)
    lam=vals[0]
    num=max(4*np.linalg.norm(first-second,ord=2),64*EPS*max(1.,np.linalg.norm(second,ord=2)))
    stats={"lambda_min":float(lam),"lambda_min_coarse":float(lam0),"noise_bound":float(num),"nfree":len(i)}
    if lam>=-num:
        return stats|{"status":"UNCERTAIN_CURVATURE"},None
    v=np.zeros_like(x); v[i]=vecs[:,0]*widths[i]
    return stats|{"status":"NEGATIVE_CURVATURE","direction":v.tolist()},v


def feasible_radius(x,v,lo,hi):
    best= np.divide(hi-x,v,out=np.full_like(x,np.inf),where=v>0)
    other=np.divide(lo-x,v,out=np.full_like(x,np.inf),where=v<0)
    return float(np.minimum(best,other).min())


def solve_protected(ctx,mode,policy,geometry_limits,record=False,start=None):
    if mode not in ("B2","B3","B4"):
        raise ValueError(mode)
    has_geometry=mode in ("B3","B4")
    hard=mode=="B4"
    settings=policy["saddle"]
    conf=policy["line_search"]
    stop=ctx.settings
    c1=conf["c1"]
    counts=counts_default()
    obj=[]; trace=[]; trials=[]; curvature=[]
    x=ctx.x0.copy() if start is None else np.asarray(start,dtype=float).copy()
    guard=GeometryGuard(ctx,geometry_limits) if has_geometry else None
    mem=[]
    def F(y,event,with_g=False):
        if counts["f"]>=stop["maxfun"]:
            raise EvaluationLimit()
        counts["f"]+=1
        if with_g:
            value,g=ctx.model.analytic(y)
            counts["g"]+=1
        else:
            value=ctx.model.vector(y)
            g=None
        compact_trial(obj,record,call=counts["f"],event=event,f=float(value))
        if not np.isfinite(value) or (g is not None and not np.isfinite(g).all()):
            raise FloatingPointError("Nonfinite Stage 2 loss or gradient")
        return value,g

    def fg(y,event):
        return F(y,event,True)

    def trial(y,kind,alpha,direction,cur=None):
        # Evaluate native branch value even if the following guard rejects.
        f1,_=F(y,kind)
        reason=None
        own=None
        kink=False
        if hard:
            edge=guard.boundary(x,y)
            if edge=="LJ_HARD_JUMP":
                reason=edge
                counts["hard_jump_reject"]+=1
            kink=edge=="DISTANCE_FLOOR_KINK"
        if guard is not None and reason is None:
            try:
                own=guard.measure(y)
                reason=guard.accepts(own,cur)
            except (np.linalg.LinAlgError,ValueError,FloatingPointError):
                reason="GEOM_INVALID"
            if reason:
                counts["geometry_reject"]+=1
        return f1,reason,own,kink

    def add_trial(y,value,why,alpha,direction,metrics,tag):
        compact_trial(trials,record,tag=tag,iter=nit+1,x=y.tolist(),f=float(value),alpha=float(alpha),
                      previous_f=float(f),delta_f=float(value-f),direction=direction.tolist(),reason=why,
                      minimum_periodic_A=metrics["d_min_A"] if metrics else None)

    nit=0
    status="ITERATION_LIMIT"
    converged=False
    f=None;g=None
    try:
        cur=guard.measure(x) if guard is not None else None
        f,g=fg(x,"initial")
        previous_decrease=None
        while nit<=stop["maxiter"]:
            pg=projected_gradient(x,g,ctx.lo,ctx.hi)
            g_reason="PGTOL" if pg<=stop["pgtol"] else (
                      "FACTR" if previous_decrease is not None and previous_decrease<=stop["factr"]*EPS else None)
            if g_reason:
                if guard is not None:
                    if not guard.endpoint_valid(cur):
                        status="ENDPOINT_GEOMETRY"
                        break
                    counts["saddle_checks"]+=1
                    evidence,v=saddle_probe(x,ctx,guard,fg,settings)
                    compact_trial(curvature,record,at_iter=nit,projected_norm_inf=pg,trigger=g_reason,**evidence)
                    if evidence["status"] in ("STENCIL_CROSSES_BRANCH","UNCERTAIN_CURVATURE"):
                        status=evidence["status"]; break
                    if v is not None:
                        if counts["saddle_escape"]>=settings["max_escape"] or nit==stop["maxiter"]:
                            status="SADDLE_ESCAPE_BUDGET"; break
                        options=[]
                        for sign in (-1,1):
                            ray=v*sign
                            alpha=min(settings["initial_escape_radius"],settings["max_radius_fraction_of_box_edge"]*
                                      feasible_radius(x,ray,ctx.lo,ctx.hi))
                            for _ in range(settings["max_escape_backtracks"]):
                                if alpha<=0:
                                    break
                                y=np.clip(x+alpha*ray,ctx.lo,ctx.hi)
                                z,why,own,kink=trial(y,"escape_trial",alpha,ray,cur)
                                if why is None and z>f+0.5*c1*evidence["lambda_min"]*alpha**2:
                                    why="CURVATURE_ARMIJO"
                                    counts["armijo_reject"]+=1
                                add_trial(y,z,why,alpha,ray,own,"saddle_escape")
                                if why is None:
                                    options.append((z,sign,y,own,kink));break
                                alpha*=conf["backtrack_factor"]
                        if not options:
                            status="SADDLE_ESCAPE_UNSAFE";break
                        _,_,x,cur,kink=min(options,key=lambda q:(q[0],q[1]))
                        f,g=fg(x,"accepted_saddle_ray")
                        counts["saddle_escape"]+=1
                        counts["kink_restart"]+=bool(kink)
                        nit+=1
                        mem.clear()
                        previous_decrease=None
                        compact_trial(trace,record,iteration=nit,event="SADDLE_ESCAPE",x=x.tolist(),
                                      f=float(f),gradient_norm=float(np.linalg.norm(g)))
                        continue
                status=g_reason
                converged=True
                break
            if nit>=stop["maxiter"]:
                break
            direction=make_direction(g,x,ctx.lo,ctx.hi,mem)
            alpha=1.
            accepted=False
            for _ in range(stop["maxls"]):
                y=np.clip(x+alpha*direction,ctx.lo,ctx.hi)
                step=y-x
                slope=np.dot(g,step)
                if not np.any(step) or slope>=0.:
                    compact_trial(trials,record,tag="ordinary",iter=nit+1,x=y.tolist(),f=None,alpha=alpha,
                                  previous_f=float(f),delta_f=None,direction=direction.tolist(),reason="NO_DESCENT_STEP",
                                  minimum_periodic_A=None)
                    counts["armijo_reject"]+=1
                else:
                    z,reason,geo,kink=trial(y,"ordinary_trial",alpha,direction,cur)
                    if reason is None and z>f+c1*slope:
                        reason="ARMIJO"
                        counts["armijo_reject"]+=1
                    add_trial(y,z,reason,alpha,direction,geo,"ordinary")
                    if reason is None:
                        accepted=True
                        break
                alpha*=conf["backtrack_factor"]
            if not accepted:
                status="LINE_SEARCH_FAILED";break
            new,g1=fg(y,"accepted_FG")
            previous_decrease=(f-new)/max(1.,abs(f),abs(new))
            diff=g1-g
            ip=np.dot(step,diff)
            if kink:
                counts["kink_restart"]+=1;mem.clear()
            elif ip>EPS**.5*np.linalg.norm(step)*np.linalg.norm(diff):
                mem.append((step,diff,1./ip))
                mem=mem[-stop["m"]:]
            x,f,g,cur=y,new,g1,geo
            nit+=1
            compact_trial(trace,record,iteration=nit,event="ACCEPT",x=x.tolist(),f=float(f),
                          gradient_norm=float(np.linalg.norm(g)),alpha=float(alpha),step_l2=float(np.linalg.norm(step)),
                          objective_calls=counts["f"])
    except EvaluationLimit:
        status="FUNCTION_LIMIT"
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        status="NONFINITE_OR_INVALID"
    return {"x":x,"value":None if f is None else float(f),"status":status,
            "nit":nit,"converged":converged,"counts":dict(counts),"iterations":trace,
            "objective_calls":obj,"trials":trials,"curvature":curvature,"fallback_reason":None,
            "solver_gradient_inf":float(np.linalg.norm(g,ord=np.inf)) if g is not None else None}


class EvaluationLimit(RuntimeError):
    pass

