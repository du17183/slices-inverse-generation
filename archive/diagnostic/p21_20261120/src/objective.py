"""Native pair targets plus independently calibrated distance and collision terms."""
from collections import Counter, defaultdict

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from pymatgen.core import Structure


def nominal(symbols):
    values = np.asarray([covalent_radii[atomic_numbers[name]] for name in symbols])
    if (values <= .2).any():
        raise ValueError("missing Cordero radius")
    return values


def degree_bin(degree):
    return 0 if degree <= 4 else 1 if degree <= 8 else 2


def environment(symbols, degrees, edge):
    i, j, _ = edge
    labels = sorted(((symbols[i],degree_bin(degrees[i])), (symbols[j],degree_bin(degrees[j]))))
    return tuple(labels), tuple(k for k,_ in labels)


class Calibration:
    def __init__(self, edge_rows, collision_rows, omit=None):
        self.bins = defaultdict(lambda: defaultdict(list))
        for cid, local, pair, value in edge_rows:
            if cid != omit:
                for key in (("LOCAL",local),("PAIR",pair),("GLOBAL",())):
                    self.bins[key][cid].append(value)
        self.bands = {}
        for key, per_cif in self.bins.items():
            n = sum(map(len,per_cif.values()))
            if len(per_cif)<4 or n<12:
                continue
            endpoint = np.mean([np.quantile(v,[.05,.95]) for v in per_cif.values()],axis=0)
            margin = {"LOCAL":.12,"PAIR":.18,"GLOBAL":.30}[key[0]]
            self.bands[key] = (max(.20,endpoint[0]-margin),endpoint[1]+margin,len(per_cif),n)
        collision_q = [np.quantile(v,.01) for cid,v in collision_rows.items() if cid!=omit and len(v)]
        self.collision_ratio = min(.70,.80*np.mean(collision_q))

    def estimate(self, symbols, degrees, edges):
        result=[]
        radius=nominal(symbols)
        for edge in edges:
            i,j,_=edge
            local,pair=environment(symbols,degrees,edge)
            for kind,key,weight in (("LOCAL",local,1.),("PAIR",pair,.75),("GLOBAL",(),.4)):
                band=self.bands.get((kind,key))
                if band:
                    lo,hi,k,n=band
                    r=radius[i]+radius[j]
                    result.append((lo*r,hi*r,kind,k,n,weight))
                    break
            else:
                raise ValueError("no calibration support even at global level")
        return result


def scatter(grad, first, second, value):
    np.add.at(grad,first,-value)
    np.add.at(grad,second,value)


def read_terms(bundle):
    a=bundle["kwargs"]["args"]
    return dict(target=a[2], pairs=a[3], weights=a[4], uncovered=a[10], uncovered_parameters=a[11],
                covered_parameters=a[12], covered_depth=a[13], uncovered_depth=a[14],
                repulsion_lattice=a[15], angle_weight=a[17], repulsion=a[18])


class Energy:
    def __init__(self, species, edges, terms, bands, collision_ratio, metric_frames=None):
        order=np.asarray([[i,j,*n] for i,j,n in edges],dtype=int)
        self.i,self.j,self.offsets=order[:,0],order[:,1],order[:,2:]
        self.species=species
        self.radii=nominal([str(s.symbol) for s in species])
        self.lo=np.array([b[0] for b in bands])
        self.hi=np.array([b[1] for b in bands])
        self.w=np.array([b[-1] for b in bands])
        self.ratio=collision_ratio
        self.collision_cut=max(.50,collision_ratio*(2*max(self.radii)))
        self.frames=np.asarray(metric_frames) if metric_frames is not None else np.empty((0,3,3))
        if terms:
            self.a,self.b=np.asarray(terms["pairs"],dtype=int)
            self.k=np.where(self.a==self.b,1.,terms["angle_weight"]*np.asarray(terms["weights"]))
            self.target=np.asarray(terms["target"])[self.a,self.b]
            self.excluded=np.asarray(terms["uncovered"],dtype=int).reshape(-1,2)
            self.excluded_params=np.asarray(terms["uncovered_parameters"]).reshape(-1,2)
            self.base=np.asarray(terms["repulsion_lattice"])
            self.covered_depth=float(terms["covered_depth"])
            self.uncovered_depth=float(terms["uncovered_depth"]) if terms["repulsion"] else 0.
            self.covered_parameters=np.asarray(terms["covered_parameters"])
        else:
            self.a=self.b=np.empty(0,dtype=int)
            self.k=self.target=np.empty(0)
            self.excluded=np.empty((0,2),dtype=int)
            self.excluded_params=np.empty((0,2))
            self.base=np.eye(3)
            self.covered_depth=self.uncovered_depth=0.

    def compute(self, x, lattice, edge_weight, collision_weight):
        grad=np.zeros_like(x)
        metric_grad=np.zeros(len(self.frames))
        arc=x[self.j]-x[self.i]+self.offsets
        cart=arc@lattice
        distance=np.linalg.norm(cart,axis=1)
        residual=np.einsum("ij,ij->i",cart[self.a],cart[self.b])-self.target
        native=float(np.dot(self.k,residual**2))
        native_scale=max(len(residual),1)*81.
        dcart=np.zeros_like(cart)
        co=2*self.k*residual
        np.add.at(dcart,self.a,co[:,None]*cart[self.b]/native_scale)
        np.add.at(dcart,self.b,co[:,None]*cart[self.a]/native_scale)
        if len(self.frames):
            metric_grad+=np.einsum("n,ni,fij,nj->f",co,arc[self.a],self.frames,arc[self.b])/native_scale
        if self.covered_depth:
            raise ValueError("non-default covered repulsion needs separate audit")
        exa,exb=self.excluded.T
        xd=(x[exb]-x[exa])@self.base
        dr=np.linalg.norm(xd,axis=1)
        active=(dr<self.excluded_params[:,0]) & (self.uncovered_depth!=0.)
        if active.any():
            rl=np.maximum(1e-8,dr[active])
            sigma=self.excluded_params[active,1]
            value=4*self.uncovered_depth*(sigma/rl)**12
            native+=float(value.sum())
            gradient=xd[active]*(-12*value/rl**2/native_scale)[:,None]
            scatter(grad,exa[active],exb[active],EMAIL_REDACTED.T)
        # Squared hinge has derivative 0 when distance is within its interval.
        v=np.maximum(0.,self.lo-distance)+np.maximum(0.,distance-self.hi)
        signed=distance-np.clip(distance,self.lo,self.hi)
        edge_scale=max(self.w.sum(),1)*9.
        edge_loss=float(np.dot(self.w,v**2)/edge_scale)
        slope=edge_weight*2*self.w*signed/edge_scale
        safe=np.maximum(distance,1e-12)
        dcart+=cart*(slope/safe)[:,None]
        if len(self.frames):
            metric_grad+=np.einsum("n,ni,fij,nj->f",slope/(2*safe),arc,self.frames,arc)
        scatter(grad,self.i,self.j,dcart@lattice.T)
        collision_loss=0.
        n_collision=0
        min_collision_ratio=None
        if collision_weight is not None:
            s=Structure(lattice,self.species,x)
            i,j,offset,_=s.get_neighbor_list(self.collision_cut)
            keep=(i<j) | ((i==j) & ((offset[:,0]>0) | ((offset[:,0]==0) & ((offset[:,1]>0) |
                   ((offset[:,1]==0) & (offset[:,2]>0))))))
            i,j,offset=i[keep],j[keep],offset[keep]
            a=x[j]-x[i]+offset
            c=a@lattice
            d=np.linalg.norm(c,axis=1)
            threshold=np.maximum(.50,self.ratio*(self.radii[i]+self.radii[j]))
            collision=np.maximum(0.,threshold-d)
            n_collision=int((collision>.02).sum())
            if len(d):
                min_collision_ratio=float(np.min(d/threshold))
            scale=max(len(x),1)*9.
            collision_loss=float(np.dot(collision,collision)/scale)
            if collision_weight:
                slope=-2*collision_weight*collision/(scale*np.maximum(d,1e-12))
                scatter(grad,i,j,(slope[:,None]*c)@lattice.T)
                if len(self.frames):
                    metric_grad+=np.einsum("n,ni,fij,nj->f",slope/2,a,self.frames,a)
        objective=native/native_scale+edge_weight*edge_loss+(collision_weight or 0)*collision_loss
        return objective,grad,metric_grad,dict(native=native,edge_loss=edge_loss,collision_loss=collision_loss,
            n_collision=n_collision, min_collision_ratio=min_collision_ratio, edge_satisfied=float(np.mean(v<=.02)),
            mean_violation_A=float(v.mean()),max_violation_A=float(v.max()),distance=distance,violations=v)
