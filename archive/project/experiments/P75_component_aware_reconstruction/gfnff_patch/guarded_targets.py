"""Isolated GFN-FF target assembly with separate radial and angular slots."""
import math
import numpy as np


class TargetDomainError(ValueError):
    pass


def sqrt_norm2(value, rounding_bound=0.):
    """Only callers using a derived upstream error bound may enable negative zero repair."""
    x=float(value)
    if not math.isfinite(x) or not math.isfinite(rounding_bound) or rounding_bound<0:
        raise TargetDomainError("Nonfinite value or invalid bound")
    if x<0:
        if rounding_bound and x>=-rounding_bound:
            return 0.,True
        raise TargetDomainError("Squared norm outside certified domain")
    return math.sqrt(x),False


def records(data,original):
    original=np.asarray(original,dtype=np.int64)
    if original.ndim!=2 or original.shape[1]!=2:
        raise TargetDomainError("unexpected original bond shape")
    inv=original[:,::-1]
    b=np.asarray(data["blist"],dtype=np.int64)
    l=np.asarray(data["vbond"],dtype=np.float64)
    a=np.asarray(data["alist"],dtype=np.int64)
    vals=np.asarray(data["vangl"],dtype=np.float64)
    if b.ndim!=2 or b.shape[1]!=2 or l.ndim!=2 or len(b)!=len(l) or l.shape[1]<4:
        raise TargetDomainError("unexpected bond data dimensions")
    if a.size:
        if a.ndim!=2 or a.shape[1]<3 or vals.ndim!=2 or vals.shape[1]<2 or len(a)!=len(vals):
            raise TargetDomainError("unexpected angle data dimensions")
    first_bond=[]
    for i,key in enumerate(original):
        matches=np.flatnonzero(np.all(b==key,axis=1))
        if not len(matches):
            matches=np.flatnonzero(np.all(b==inv[i],axis=1))
        if not len(matches):
            raise TargetDomainError(f"Missing GFN-FF bond for slot {i}")
        val=l[matches[0]]
        length=float(val[3])
        scale=float(val[2])
        if not math.isfinite(length) or length<0 or math.isinf(scale):
            raise TargetDomainError(f"Invalid radial domain for slot {i}")
        first_bond.append((length,1. if math.isnan(scale) else abs(scale)))
    angle=[]
    for i,t in enumerate(a):
        def match(pair):
            f=np.flatnonzero(np.all(original==pair,axis=1))
            if len(f):return int(f[0]),1
            h=np.flatnonzero(np.all(inv==pair,axis=1))
            if len(h):return int(h[0]),-1
            return None,0
        x,sx=match(t[[0,1]])
        y,sy=match(t[[0,2]])
        if x is None or y is None:continue
        v,weight=map(float,vals[i,:2])
        if not math.isfinite(v) or not math.isfinite(weight):
            raise TargetDomainError(f"Invalid angular input {i}")
        angle.append(dict(slot=[x,y],rows=t.tolist(),source_index=i,sign=sx*sy,theta=v,weight=abs(weight)))
    return first_bond,angle


def assemble(radial,angle,*,bond_scaling=1.05,dtype=np.float64,guard=True):
    """Return a typed result and all conflicts. The projection is diagnostic on rejection."""
    cast=dtype
    values=np.array([round((length*0.529177*1.05*bond_scaling)**2,5) if cast is np.float64
                  else cast(np.round(cast(cast(cast(cast(length)*cast(.529177))*cast(1.05))*cast(bond_scaling))**cast(2),5))
                  for length,_ in radial],dtype=cast)
    if not np.isfinite(values).all() or (values<0).any():
        raise TargetDomainError("Nonfinite or negative radial target")
    target=np.diag(values)
    angle_slots=[]
    angle_weights=[]
    collisions=[]
    failure=None
    mu=np.finfo(dtype).eps
    for row in angle:
        i,j=row["slot"]
        a,b=(values[i],values[j]) if guard else (target[i,i],target[j,j])
        if a<0 or b<0:
            failure=dict(row,sqrt_inputs=[float(a),float(b)])
            break
        c=math.cos(row["theta"]) if cast is np.float64 else np.cos(cast(row["theta"]))
        if cast is np.float64:
            v=row["sign"]*math.sqrt(float(a))*math.sqrt(float(b))*c
        else:
            v=cast(cast(cast(row["sign"])*np.sqrt(cast(a)))*np.sqrt(cast(b))*c)
        if not math.isfinite(v):
            raise TargetDomainError("Nonfinite angle target")
        if i==j:
            # For one arc and its oriented copy the mathematical diagonal is the radial square.
            limit=float(16*mu*max(1,abs(float(values[i])),abs(float(v))))
            agree=bool(abs(float(values[i])-v)<=limit)
            collisions.append(dict(row,radial=float(values[i]),projected_value=float(v),compatible=agree,
                                   tolerance=limit,before=float(target[i,i])))
            if guard and not agree:
                continue
        if not guard or i!=j:
            target[i,j]=v
        angle_slots.append([i,j])
        angle_weights.append(row["weight"])
    bond_weight=[w for _,w in radial]
    denom_angle=max(angle_weights,default=0)
    denom_bond=max(bond_weight,default=0)
    if (angle_weights and denom_angle==0) or (bond_weight and denom_bond==0):
        raise TargetDomainError("Zero weight normalizer")
    idxs=angle_slots+[[i,i] for i in range(len(radial))]
    weights=[round(w/denom_angle,2) for w in angle_weights]+[round(w/denom_bond,2) for w in bond_weight]
    status=("OLD_SQRT_DOMAIN" if failure else
            "INCONSISTENT_CONSTRAINTS" if guard and any(not r["compatible"] for r in collisions)
            else "SUCCESS")
    return dict(matrix=target,radial=values,indices=np.asarray(idxs,dtype=np.int64).T,weights=weights,
                collisions=collisions,failure=failure,status=status)
