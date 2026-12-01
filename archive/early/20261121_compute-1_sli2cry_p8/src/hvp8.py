"""Small-matrix reference and matrix-free operators for a strictly free box face."""
from collections import Counter
import time

import numpy as np

from common8 import SPEC,segment_crosses_quadratic,delta_metrics

D=SPEC["direction"]
EPS=np.finfo(float).eps


class BranchError(ValueError):
    pass


class Face:
    def __init__(self,ctx,x,scaled=True,counts=None,trace=None):
        self.x=np.asarray(x).copy()
        self.ctx=ctx
        w=ctx.hi-ctx.lo
        full=np.divide(self.x-ctx.lo,w,out=np.zeros_like(w),where=w>0)
        self.free=np.flatnonzero((full>D["free_eps_normalized"])&(full<1-D["free_eps_normalized"]))
        self.width=w[self.free] if scaled else np.ones(len(self.free))
        self.counts=Counter() if counts is None else counts
        self.trace=trace
        self.model=ctx.model
        self.r0=self.vector(self.x)
        self.g0=None
        if self.model.kb!=0:
            raise ValueError("HVP verified only for frozen native zero bonded repulsion")

    @property
    def dim(self):
        return len(self.free)

    def vector(self,x):
        m=self.model
        return (m.pc+m.pt@x[m.k:].reshape(-1,3))@m.scaled

    def ray(self,z):
        out=np.zeros_like(self.x)
        out[self.free]=self.width*z
        return out

    def radius(self,d):
        lo,hi=self.ctx.lo,self.ctx.hi
        return max(0.,min(np.divide(hi-self.x,d,out=np.full_like(d,np.inf),where=d>0).min(),
                          np.divide(lo-self.x,d,out=np.full_like(d,np.inf),where=d<0).min()))

    def safe(self,y):
        if not np.isfinite(y).all() or np.any(y<self.ctx.lo) or np.any(y>self.ctx.hi):
            return False
        if np.array_equal(y,self.x):
            return True
        m=self.model
        r=self.vector(y)
        return not (np.any(segment_crosses_quadratic(self.r0,r,m.cut)) or
                    np.any(segment_crosses_quadratic(self.r0,r,np.full_like(m.cut,1e-8))))

    def step(self,d,wanted):
        h=min(wanted,.35*self.radius(d),.35*self.radius(-d))
        if h<D["hvp_min_h"]:
            raise BranchError("two-sided feasible stencil too short")
        if not self.safe(self.x+h*d) or not self.safe(self.x-h*d):
            raise BranchError("stencil crosses a native branch")
        return h

    def get_gradient(self,x):
        self.counts["F_analytic"]+=1
        self.counts["G_analytic"]+=1
        f,g=self.model.analytic(x)
        if not np.isfinite(f) or not np.isfinite(g).all():
            raise BranchError("nonfinite F/G")
        return g[self.free]*self.width

    def base_gradient(self):
        if self.g0 is None:
            self.g0=self.get_gradient(self.x)
        return self.g0

    def product(self,z,step=None,method="central"):
        t=time.perf_counter()
        self.counts["HVP"]+=1
        unit=np.linalg.norm(z)
        if not unit:
            return np.zeros_like(z)
        u=np.asarray(z)/unit
        d=self.ray(u)
        try:
            h=self.step(d,D["hvp_step_normalized"] if step is None else step)
            p=self.get_gradient(self.x+h*d)
            if method=="central":
                m=self.get_gradient(self.x-h*d)
                result=(p-m)/(2*h)
            elif method=="forward":
                result=(p-self.base_gradient())/h
            else:
                raise ValueError(method)
        except BranchError as ex:
            if self.trace is not None:
                self.trace.append({"method":method,"status":str(ex),"direction":u.tolist(),"wall_s":time.perf_counter()-t})
            raise
        if self.trace is not None:
            self.trace.append({"method":method,"status":"OK","h":h,"direction":u.tolist(),
                               "quotient":float(u@result),"wall_s":time.perf_counter()-t})
        return result*unit

    def scalar_reference(self,z,step):
        d=self.ray(z)
        h=self.step(d,step)
        f=self.ctx.value
        return float(((f(self.x+h*d)-f(self.x))+(f(self.x-h*d)-f(self.x)))/(h*h))

    def dense(self):
        if not self.dim:
            return np.zeros((0,0))
        H=np.column_stack([self.product(e) for e in np.eye(self.dim)])
        return (H+H.T)/2


class TorchScalar:
    """Independent dense expression, differentiated twice on each smooth branch."""
    def __init__(self,ctx):
        import torch
        self.t=torch
        m=ctx.model; self.model=m
        arr=lambda q:torch.as_tensor(q,device="cpu")
        self.inv=arr(ctx.args[6]); self.cycles=arr(ctx.args[5])
        self.groups=arr(m.groups); self.corr=arr(m.corr)
        self.i,self.j=arr(m.i),arr(m.j)
        self.w,self.goal=arr(m.w),arr(m.target)
        self.path=arr(m.s); self.pairs=arr(m.pairs)
        self.scale=arr(m.scaled); self.cut=arr(m.cut); self.sig=arr(m.sig)
    def value(self,x):
        t=self.t;m=self.model
        d=x[:m.k][self.groups]; z=x[m.k:].reshape(-1,3)
        a=EMAIL_REDACTED((self.cycles,z))
        s=d.sqrt()
        G=self.corr*s[:,None]*s[None,:]
        G=G-t.diag(G.diagonal())+t.diag(d)
        gram=a@G@a.T
        fit=(self.w*(gram[self.i,self.j]-self.goal).square()).sum()
        p=self.path@EMAIL_REDACTED
        delta=p[self.pairs[:,0]]-p[self.pairs[:,1]]
        r=(delta.square().sum(1).clamp_min(1e-16)).sqrt()
        active=r<self.cut
        return fit+(4*m.ku*(self.sig[active]/r[active])**12).sum()
    def hvp(self,face,z):
        t=self.t
        x=t.tensor(face.x,dtype=t.float64,device="cpu",requires_grad=True)
        v=t.tensor(face.ray(z),dtype=t.float64,device="cpu")
        f=self.value(x)
        g,=t.autograd.grad(f,x,create_graph=True)
        hg,=t.autograd.grad((g*v).sum(),x)
        return hg.detach().numpy()[face.free]*face.width, f.item()


def lance(op,n,rng,kmax=None):
    """Reorthogonalized Krylov recurrence; select smallest algebraic Ritz value."""
    if not n:
        return None
    maxk=min(n,D["lanczos_max"] if kmax is None else kmax)
    u=rng.normal(size=n);u/=np.linalg.norm(u)
    Q=[];HQ=[];events=[]
    for k in range(maxk):
        hu=op(u)
        Q.append(u);HQ.append(hu)
        qq=np.column_stack(Q);hqq=np.column_stack(HQ)
        small=qq.T@hqq
        e,V=np.linalg.eigh((small+small.T)*.5)
        a=V[:,0];candidate=qq@a
        res=hqq@a-e[0]*candidate
        r=float(np.linalg.norm(res))
        events.append({"iteration":k+1,"theta_min":float(e[0]),"ritz_residual":r})
        if r<=1e-7*max(1.,abs(e[0])):
            break
        w=hu.copy()
        for _ in range(2):
            w-=qq@(qq.T@w)
        norm=np.linalg.norm(w)
        if norm<=64*EPS*max(1.,np.linalg.norm(hu)):
            break
        u=w/norm
    return {"theta":float(e[0]),"direction":candidate,"residual":r,"iterations":len(events),"trace":events}


def power(op,n,rng,k):
    u=rng.normal(size=n);u/=np.linalg.norm(u)
    r=0.
    for i in range(k):
        v=op(u)
        r=float(u@v)
        l=float(np.linalg.norm(v))
        if l==0:
            return r,u,i+1,0.
        residual=float(np.linalg.norm(v-r*u))
        if i+1==k:
            return r,u,k,residual
        u=v/l


def confirm(face,u):
    u=np.asarray(u)/np.linalg.norm(u)
    coarse=float(EMAIL_REDACTED(u,D["hvp_step_normalized"]))
    fine=float(EMAIL_REDACTED(u,D["hvp_step_normalized"]/2))
    # Derivative uncertainty from the two measured scales. Uncertainty floor
    # is also sensitive to the loss scale of a catastrophic clamp state.
    f=face.ctx.value(face.x);face.counts["F_native_scalar"]+=1
    num=max(D["noise_abs_min"],4*abs(fine-coarse),
            32*EPS*max(1.,abs(f))/(D["hvp_step_normalized"]**2))
    return {"curvature":fine,"coarse":coarse,"uncertainty":float(num),"negative":bool(fine < -num)}

