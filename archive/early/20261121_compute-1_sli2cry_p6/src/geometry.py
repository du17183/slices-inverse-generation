"""Original Stage 2 objective, with indexed residuals and exact branch gradients."""
import numpy as np


class GeometryObjective:
    def __init__(self, args):
        (ndim, order, target, inds, weights, cyc, inverse, n, paths, spanning,
         uncovered, uparams, cparams, kcovered, kuncovered, scaled, _symbols,
         angle_weight, repul, lattice_type, metric_std) = args
        if ndim != 3:
            raise ValueError("only the official three-dimensional Stage 2 path")
        self.n, self.ne = n, len(inverse)
        self.groups = np.asarray({1:[0,0,0],21:[0,1,1],22:[0,1,0],23:[0,0,1],3:[0,1,2]}[lattice_type])
        self.k = int(self.groups.max()+1)
        self.nv = self.k+3*(order-1)
        self.assign = np.eye(self.k)[self.groups]
        inverse = np.asarray(inverse, dtype=float)
        cyc = np.asarray(cyc, dtype=float)
        self.c = inverse[:, :len(cyc)] @ cyc
        self.t = inverse[:, len(cyc):]
        initial = np.asarray(metric_std, dtype=float)
        self.corr = initial/np.sqrt(np.outer(np.diag(initial), np.diag(initial)))
        self.i, self.j = np.asarray(inds, dtype=int)
        self.bond = self.i == self.j
        self.target = np.asarray(target)[self.i,self.j]
        self.w = np.where(self.bond, 1., angle_weight*np.asarray(weights))
        self.bsig = np.asarray(cparams)[self.i[self.bond], 1]
        self.kb = kcovered
        self.ku = kuncovered
        self.scaled = np.asarray(scaled, dtype=float)

        # Accumulate signed paths exactly in native graph order, once per context.
        self.s = np.zeros((n, self.ne))
        for i in range(1,n):
            path = paths[str(i+1)]
            for a, b in zip(path,path[1:]):
                for u,v,label in spanning:
                    if {a,b} == {u,v}:
                        self.s[i, int(label[1:])-1] += 1 if a == u else -1
        self.pairs = np.asarray(uncovered if repul else [], dtype=int).reshape(-1,2)
        self.cut, self.sig = (np.asarray(uparams).T if repul and len(uncovered)
                              else (np.empty(0), np.empty(0)))
        self.p = self.s[self.pairs[:,0]]-self.s[self.pairs[:,1]]
        self.pc = self.p @ self.c
        self.pt = self.p @ self.t

    def unpack(self, x):
        d = x[:self.k][self.groups]
        z = x[self.k:].reshape(-1,3)
        sq = np.sqrt(d)
        g = (self.corr * sq[:,None]) * sq[None,:]
        g.flat[::4] = d
        return d,z,g

    def bond_angle(self, d, z, g, gradient):
        a = self.c + self.t @ z
        ag = a @ g
        val = (ag[self.i]*a[self.j]).sum(axis=1)
        err = val - self.target
        cost = np.dot(self.w, err**2)
        h = 2*self.w*err
        if self.kb:
            sel = val[self.bond]
            r = 4*self.kb*(self.bsig/np.sqrt(np.maximum(sel,1e-10)))**12
            cost += r.sum()
            h[self.bond] += np.where(sel>1e-10, -6*r/np.maximum(sel,1e-10), 0.)
        if not gradient:
            return cost,None
        gz = self.t[self.i].T @ (h[:,None]*ag[self.j])
        gz += self.t[self.j].T @ (h[:,None]*ag[self.i])
        gmetric = (h[:,None]*a[self.i]).T @ a[self.j]
        q = self.assign/d[:,None]
        gd = q.T @ (0.5*(gmetric*g+(gmetric*g).T).sum(axis=1))
        return cost,np.r_[gd,gz.ravel()]

    def repulsion(self,z,gradient):
        delta = (self.pc+self.pt@z) @ self.scaled
        distance = np.sqrt(np.sum(delta**2,axis=1))
        r = np.maximum(distance,1e-8)
        active = r < self.cut
        loss = 4*self.ku*(self.sig[active]/r[active])**12
        if not gradient:
            return loss.sum(),None
        smooth = distance[active] > 1e-8
        deriv = (-12*loss[smooth]/r[active][smooth]**2)[:,None]*delta[active][smooth]
        gz = self.pt[active][smooth].T @ deriv @ self.scaled.T
        return loss.sum(), np.r_[np.zeros(self.k),gz.ravel()]

    def analytic(self,x):
        d,z,g = self.unpack(x)
        f,grad = self.bond_angle(d,z,g,True)
        r,rg = self.repulsion(z,True)
        return float(f+r),grad+rg

    def vector(self,x):
        d,z,g = self.unpack(x)
        f,_ = self.bond_angle(d,z,g,False)
        r,_ = self.repulsion(z,False)
        return float(f+r)

    def branch_signature(self,x):
        d,z,g = self.unpack(x)
        a = self.c+self.t@z
        diag = ((a@g)*a).sum(axis=1)
        delta = (self.pc+self.pt@z)@self.scaled
        r = np.sqrt(np.sum(delta**2,axis=1))
        return np.r_[diag>1e-10, r>1e-8, np.maximum(r,1e-8)<self.cut]

    def sparse_metrics(self,x):
        d,z,g = self.unpack(x)
        a = self.c+self.t@z
        ag=a@g
        dg = self.assign / d[:,None]
        gdiff = 0.5*g[...,None]*(dg[:,None,:]+dg[None,:,:])
        mjac = np.einsum('ti,ijk,tj->tk', a[self.i],gdiff,a[self.j])
        zjac = (self.t[self.i,:,None]*ag[self.j,None,:]+self.t[self.j,:,None]*ag[self.i,None,:])
        jac = np.sqrt(self.w[:,None])*np.column_stack((mjac,zjac.reshape(len(self.i),-1)))
        delta = (self.pc+self.pt@z)@self.scaled
        r = np.sqrt(np.sum(delta**2,axis=1))
        live = (r>1e-8)&(r<self.cut)
        # Jacobian for the square-root residual of each active r^-12 term.
        considered = (r<self.cut)
        gdist = np.zeros((len(self.pairs),3))
        residual = np.sqrt(4*self.ku)*(self.sig[live]/r[live])**6
        gdist[live] = (-6*residual/r[live]**2)[:,None] * (delta[live]@self.scaled.T)
        rjac = (self.pt[:,:,None]*gdist[:,None,:]).reshape(len(self.pairs), 3*self.t.shape[1])
        rjac = np.column_stack((np.zeros((len(self.pairs),self.k)),rjac))
        all_jac = np.concatenate((jac,rjac[considered]))
        nd = np.count_nonzero(np.abs(all_jac)>1e-12,axis=1)
        diag = np.sum(all_jac**2,axis=0)
        return diag, {
            "matrix_t_density":float(np.mean(np.abs(self.t)>1e-12)),
            "active_residual_jacobian_density":float(nd.sum()/all_jac.size),
            "global_metric_variables":self.k,
            "avg_nonzeros_per_residual":float(nd.mean()),
            "repulsion_pairs":len(self.pairs),
            "active_repulsion_pairs":int(considered.sum()),
        }

    def diagonal_scale(self,x):
        diag,_ = self.sparse_metrics(x)
        # One diagonal Gauss–Newton metric built from the common initialization.
        # Normalization removes overall scale, preserving only anisotropy.
        positive = diag[diag>0]
        if not len(positive):
            return np.ones_like(diag)
        typical = np.median(positive)
        return np.clip(np.sqrt(typical/np.maximum(diag,typical*1e-6)),0.1,10.)


class TorchGeometry:
    def __init__(self, model, torch):
        self.m, self.torch = model, torch
        for key in ("c","t","corr","target","w","i","j","bond","bsig","pc","pt","scaled","cut","sig","groups"):
            setattr(self,key,torch.as_tensor(getattr(model,key),device="cpu"))

    def repulsion(self,z):
        delta = (self.pc+self.pt@z)@self.scaled
        r = (delta.square().sum(dim=1).clamp_min(1e-16)).sqrt()
        live = r < self.cut
        return (4*self.m.ku*(self.sig[live]/r[live])**12).sum()

    def evaluate(self,x,mixed=False):
        t,m=self.torch,self.m
        xx=t.tensor(x,dtype=t.float64,device="cpu",requires_grad=True)
        z=xx[m.k:].reshape(-1,3)
        rep=self.repulsion(z)
        if mixed:
            d, zz, g = m.unpack(x)
            f, fg = m.bond_angle(d,zz,g,True)
            rep.backward()
            return float(f+rep.item()),fg+xx.grad.detach().numpy()
        d=xx[:m.k][self.groups]
        sq=d.sqrt()
        g=(self.corr*sq[:,None])*sq[None,:]
        g=g-t.diag(g.diagonal())+t.diag(d)
        a=self.c+self.t@z
        ip=((a@g)[self.i]*a[self.j]).sum(1)
        f=(self.w*(ip-self.target).square()).sum()+rep
        if m.kb:
            r=ip[self.bond].clamp_min(1e-10).sqrt()
            f=f+(4*m.kb*(self.bsig/r)**12).sum()
        f.backward()
        return f.item(),xx.grad.detach().numpy()

