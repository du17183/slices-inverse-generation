"""Finite periodic lift certificates with exact image arithmetic."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import heapq
import time

import numpy as np

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import recover as p21_recover
from objective import Calibration, Energy, nominal, read_terms
from p21_common import (degree,direct_graph,gkeys,manifest,neighbors,slot_keys,structure,vectors)
from p22_data import OUT,arm_data,calibration,cohort,geometry,read,recs,save,sha,store,jdump
from periodic_graph_validator import edge_key
from periodic_relation import relation,check_witness

EPS=1e-7
CORNERS=np.array(list(product((-1,1),repeat=3)))


def proof(kind,needed,available,conditions,**extra):
    if needed<=available+EPS:
        return None
    return dict(kind=kind,required_lower_A=float(needed),available_upper_A=float(available),
                gap_A=float(needed-available),constraints=conditions,
                scope="FIXED_L_TRANSLATION_GAUGE_COORDINATE_BOX_CALIBRATED_INTERVALS",
                status="CHECKABLE_NECESSARY_CONDITION",**extra)


def limits(coords,lattice,i,j,shift):
    shift=np.array(shift)
    point=(coords[j]-coords[i]+shift)@lattice
    radius=0 if i==j else .35 if i==0 or j==0 else .70
    corners=point+radius*CORNERS@lattice
    upper=float(np.linalg.norm(corners,axis=1).max())
    n=np.linalg.norm(point)
    if n:
        direction=point/n
        lower=max(0.,n-radius*np.sum(abs(lattice@direction)))
    else:
        lower=0.
    return lower,upper


def lift_paths(edges,cap=4,n_limit=2):
    graph=defaultdict(list)
    for idx,(i,j,n,lo,hi) in enumerate(edges):
        graph[i].append((j,tuple(n),idx,hi))
        graph[j].append((i,tuple(-x for x in n),idx,hi))
    for start in sorted(graph):
        queue=[(0.,0,start,(0,0,0),())]
        best={}
        while queue:
            d,k,i,shift,path=heapq.heappop(queue)
            if (k,i,shift) in best:
                continue
            best[k,i,shift]=d
            if path:
                yield start,i,shift,d,path
            if k>=cap:
                continue
            for j,n,idx,u in graph[i]:
                new=tuple(a+b for a,b in zip(shift,n,strict=True))
                if max(map(abs,new))<=n_limit and (k+1,j,new) not in best:
                    heapq.heappush(queue,(d+u,k+1,j,new,path+((idx,i,j,n),)))


def detect(s,edges,ratio):
    coords=s.frac_coords
    lat=s.lattice.matrix
    rad=nominal([site.specie.symbol for site in s])
    case={}
    def add(c):
        if c is None:
            return
        # One strongest representative per type and constrained periodic pair.
        key=(c["kind"],str(c.get("pair")))
        if key not in case or c["gap_A"]>case[key]["gap_A"]:
            case[key]=c
    intervals={}
    for k,(i,j,n,lo,hi) in enumerate(edges):
        hard_lo=max(0.,lo-.02)
        hard_hi=hi+.02
        pair=edge_key(i,j,n)
        intervals[pair]=(k,hard_lo,hard_hi)
        gmin,gmax=limits(coords,lat,i,j,n)
        category="FIXED_SELF_IMAGE" if i==j else "BOX_EDGE"
        add(proof(category+"_TOO_LONG",gmin,hard_hi,["coordinate_domain","edge_upper"],pair=pair,edge_id=k))
        add(proof(category+"_TOO_SHORT",hard_lo,gmax,["coordinate_domain","edge_lower"],pair=pair,edge_id=k))
        add(proof("ECONN_CUTOFF_CONFLICT",gmin,10.,["coordinate_domain","native_cutoff"],pair=pair,edge_id=k))
        lower=max(.50,ratio*(rad[i]+rad[j]))-.02
        add(proof("EDGE_COLLISION_INTERVAL_CONFLICT",lower,hard_hi,["collision_lower","edge_upper"],pair=pair,edge_id=k))
    for i,j,n in neighbors(s,max(.50,2*ratio*max(rad))):
        _,gmax=limits(coords,lat,i,j,n)
        lower=max(.50,ratio*(rad[i]+rad[j]))-.02
        add(proof("FIXED_IMAGE_COLLISION" if i==j else "BOX_COLLISION",lower,gmax,
                  ["collision_lower","coordinate_domain"],pair=(i,j,n),is_target=edge_key(i,j,n) in intervals))
    for start,end,n,upper,path in lift_paths([(i,j,n,max(0.,lo-.02),hi+.02) for i,j,n,lo,hi in edges]):
        pair=edge_key(start,end,n)
        k,lo,hi=intervals.get(pair,(None,0.,None))
        if k is not None and len(path)>1 and all(edge[0]!=k for edge in path):
            add(proof("LIFT_TRIANGLE" if len(path)==2 else "LIFT_ALTERNATIVE_PATH",lo,upper,
                      ["edge_lower",*[f"edge_upper:{e[0]}" for e in path]],pair=pair,edge_id=k,path=path,
                      path_start=start,path_end=end,path_translation=n))
        if start==end and any(n):
            required=np.linalg.norm(n@lat)
            add(proof("LIFT_PERIODIC_CLOSURE",required,upper,
                       ["fixed_lattice",*[f"edge_upper:{e[0]}" for e in path]],pair=pair,path=path,
                       path_start=start,path_end=end,path_translation=n))
        collision_lower=max(.50,ratio*(rad[start]+rad[end]))-.02
        if k is None and (start!=end or any(n)):
            add(proof("LIFT_NONEDGE_COLLISION",collision_lower,upper,
                       ["collision_lower",*[f"edge_upper:{e[0]}" for e in path]],pair=pair,path=path,
                       path_start=start,path_end=end,path_translation=n))
    return list(case.values())


def validate(c,s,edges,ratio):
    # Independent reconstruction of bounds and unwrapped path from the saved indexed subset.
    i,j,n=c["pair"]
    lat=s.lattice.matrix
    radius=nominal([site.specie.symbol for site in s])
    kind=c["kind"]
    if kind.startswith("LIFT_"):
        idx=c["path_start"]
        shift=np.zeros(3,dtype=int)
        upper=0.
        for k,u,v,t in c["path"]:
            assert idx==u
            e=edges[k]
            assert edge_key(u,v,t)==edge_key(*e[:3])
            upper+=e[4]+.02
            shift+=t
            idx=v
        assert idx==c["path_end"] and np.array_equal(shift,c["path_translation"])
        assert edge_key(c["path_start"],idx,tuple(shift))==tuple(c["pair"])
        if kind=="LIFT_PERIODIC_CLOSURE":
            assert idx==c["path_start"]
            lower=np.linalg.norm(shift@lat)
        elif kind=="LIFT_NONEDGE_COLLISION":
            lower=max(.50,ratio*(radius[i]+radius[j]))-.02
        else:
            assert all(k!=c["edge_id"] for k,*_ in c["path"])
            lower=max(0.,edges[c["edge_id"]][3]-.02)
        assert np.isclose(upper,c["available_upper_A"],atol=1e-9)
        assert np.isclose(lower,c["required_lower_A"],atol=1e-9)
    else:
        lo,hi=limits(s.frac_coords,lat,i,j,n)
        options={
            "FIXED_IMAGE_COLLISION":(max(.50,ratio*(radius[i]+radius[j]))-.02,hi),
            "BOX_COLLISION":(max(.50,ratio*(radius[i]+radius[j]))-.02,hi),
            "ECONN_CUTOFF_CONFLICT":(lo,10.),
        }
        if c.get("edge_id") is not None:
            e=edges[c["edge_id"]]
            assert edge_key(*e[:3])==tuple(c["pair"])
            options.update(FIXED_SELF_IMAGE_TOO_LONG=(lo,e[4]+.02),BOX_EDGE_TOO_LONG=(lo,e[4]+.02),
                FIXED_SELF_IMAGE_TOO_SHORT=(max(0.,e[3]-.02),hi),BOX_EDGE_TOO_SHORT=(max(0.,e[3]-.02),hi),
                EDGE_COLLISION_INTERVAL_CONFLICT=(max(.50,ratio*(radius[i]+radius[j]))-.02,e[4]+.02))
        lower,upper=options[kind]
        assert np.isclose(upper,c["available_upper_A"],atol=1e-9)
        assert np.isclose(lower,c["required_lower_A"],atol=1e-9)
    assert lower>upper+EPS


def witness(s,s0,g,orders,bands,ratio,system,sg=None):
    if len(s)!=len(s0) or not np.allclose(s.lattice.matrix,s0.lattice.matrix,atol=1e-8,rtol=0):
        return None
    delta=s.frac_coords-s0.frac_coords
    if np.max(abs(delta[0]))>1e-8 or np.max(abs(delta))>.35000001:
        return None
    d=np.linalg.norm(vectors(orders,s.frac_coords,s.lattice.matrix),axis=1)
    if any(v<l-.02 or v>u+.02 for v,(l,u,*_) in zip(d,bands,strict=True)):
        return None
    radial=nominal(g.symbols)
    near=neighbors(s, max(.5,2*max(radial)*ratio))
    if any(v<max(.5,ratio*(radial[i]+radial[j]))-.02 for (i,j,_),v in near.items()):
        return None
    distance=min(neighbors(s,10.).values(),default=None)
    if distance is None or distance<.5 or s.volume/len(s)<2.:
        return None
    sga=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5)
    if sga.get_crystal_system()!=system:
        return None
    if sg is not None and any(SpacegroupAnalyzer(s,symprec=t,angle_tolerance=5).get_space_group_number()!=sg
                              for t in (.01,.05)):
        return None
    pred=direct_graph(s)
    label,w=relation(g,pred)
    if label!="EQUIVALENT" or not check_witness(g,pred,w["mapping"],w["basis"],w["gauge"]):
        return None
    return dict(source_graph=list(slot_keys(g)),extracted_graph=list(slot_keys(pred)),species=g.symbols,
                paired_certificate=w,lattice=s.lattice.matrix,frac_coords=s.frac_coords,periodic_vectors_A=vectors(orders,s.frac_coords,s.lattice.matrix),
                edge_order=orders,edge_distances_A=d,bands=bands,min_distance_A=distance,
                observed_sg=int(sga.get_space_group_number()),observed_system=system,structure=s.as_dict())


def entry(args):
    cid,cn=args
    start=time.monotonic()
    label=dict(id=cid,domain="REAL_CIF_POSITIVE" if cn else "FIXED_S0")
    if cn:
        s0=geometry(cid,"original")
        row=manifest()[cid+"-original"]
        g=direct_graph(s0)
        es=list(slot_keys(g))
        cal=Calibration(*p21_recover.COMMON,omit=cid)
        bands=cal.estimate(g.symbols,degree(g),es)
        ratio=cal.collision_ratio
        target_system=row["target_system"]
        sg=SpacegroupAnalyzer(s0,symprec=.01,angle_tolerance=5).get_space_group_number()
        searches=[("original",s0)]
    else:
        s0,s1,g,es,_,bands,ratio=arm_data(cid)
        row=manifest()[cid+"-S0"]
        target_system=row["target_system"]
        sg=None
        searches=[("R0",s0),("R1",s1)]+[(a,geometry(cid,a)) for a in ("RN","R2","R3")]
    edges=[(i,j,n,b[0],b[1]) for (i,j,n),b in zip(es,bands,strict=True)]
    found=None
    for stage,s in searches:
        w=witness(s,s0,g,es,bands,ratio,target_system,sg)
        if w:
            # First proven result is prespecified archive order.
            found=dict(**label,arm=stage,source_slices=row["text"],**w)
            break
    conflicts=detect(s0,edges,ratio)
    for c in conflicts:
        validate(c,s0,edges,ratio)
    if found and conflicts:
        raise RuntimeError(f"Contradictory certificates for {label}")
    status="FOUND" if found else "BOUNDED_CONFLICT" if conflicts else "UNKNOWN"
    last=searches[-1]
    rec=recs().get((cid,last[0]),{})
    return dict(**label,status=status,source_slices=row["text"],conflict_count=len(conflicts),
                elapsed_s=time.monotonic()-start,arm=found["arm"] if found else last[0],optimizer_status=rec.get("opt_message"),
                optimizer_steps=rec.get("iterations"),last_mean_violation_A=rec.get("mean_violation_A"),
                last_max_violation_A=rec.get("max_violation_A"),last_edge_satisfied=rec.get("edge_satisfied"),
                unresolved_collision_count=rec.get("collision_count"),unresolved_graph=rec.get("relation"),
                last_structure=rec.get("structure_path")),found,dict(**label,source_slices=row["text"],anchor=s0.as_dict(),
           edge_order=edges,collision_ratio=ratio,target_system=target_system,proofs=conflicts) if conflicts else None


def calibration_strata(controls):
    values=defaultdict(list)
    for cid in controls:
        s=geometry(cid,"original")
        g=direct_graph(s)
        deg=degree(g)
        group=manifest()[cid+"-original"]["target_system"]
        es=list(slot_keys(g))
        r=nominal(g.symbols)
        d=np.linalg.norm(vectors(es,s.frac_coords,s.lattice.matrix),axis=1)
        from objective import environment
        for e,dist in zip(es,d,strict=True):
            i,j,n=e
            local,pair=environment(g.symbols,deg,e)
            edge_kind="SELF_IMAGE" if i==j else "INTERCELL" if any(n) else "INTRACELL"
            for mode,key in [("SYSTEM_TYPE",(group,edge_kind)),("FULL",(group,edge_kind,local))]:
                values[mode,key].append((cid,dist/(r[i]+r[j])))
    store(OUT/"independent_cif_calibration_strata.csv",[
        dict(level=mode,stratum=jdump(key),independent_cifs=len({c for c,_ in a}),n_edges=len(a),
             q05=np.quantile([d for _,d in a],.05),q95=np.quantile([d for _,d in a],.95),
             use="DESCRIPTIVE_STRATIFICATION_FROZEN_OLD_DOMAIN")
       for (mode,key),a in sorted(values.items())])


def main():
    ids,focus,old,controls=cohort()
    calibration()
    calibration_strata(controls)
    output=[]
    proofs=[]
    wf=OUT/"feasibility_witnesses"
    cf=OUT/"conflict_certificates"
    wf.mkdir()
    cf.mkdir()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row,w,p in pool.map(entry,[(cid,False) for cid in ids]+[(cid,True) for cid in controls],chunksize=1):
            name=row["domain"]+"_"+row["id"]
            if w:
                d=wf/(name+".json")
                save(d,w)
                s=Structure.from_dict(w["structure"])
                path=wf/(name+".cif")
                s.to(filename=str(path))
                row.update(witness=str(d.relative_to(OUT)),cif=str(path.relative_to(OUT)),cif_sha=sha(path))
            if p:
                d=cf/(name+".json")
                save(d,p)
                for c in p["proofs"]:
                    proofs.append(dict(domain=row["domain"],id=row["id"],proof_path=str(d.relative_to(OUT)),
                        **{k:jdump(v) if isinstance(v,(list,tuple,dict)) else v for k,v in c.items()}))
                row["proof_path"]=str(d.relative_to(OUT))
            output.append(row)
    for old_row in p21_recover.rows(p21_recover.OUT/"technical_unevaluable.csv"):
        output.append(dict(id=old_row["candidate_id"],domain="FIXED_S0",status="DEGENERATE",source_slices=
                           manifest()[old_row["candidate_id"]+"-S0"]["text"]))
    store(OUT/"feasibility_status.csv",output)
    store(OUT/"conflict_constraints.csv",proofs or [{"status":"NONE"}])
    summary=dict(fixed=Counter(q["status"] for q in output if q["domain"]=="FIXED_S0"),
                 generated=Counter(q["status"] for q in output if q["domain"]=="FIXED_S0" and q["id"] not in controls),
                 positive=Counter(q["status"] for q in output if q["domain"]=="REAL_CIF_POSITIVE"),
                 proofs=Counter(q["kind"] for q in proofs),unique_proof_ids=len({q["id"] for q in proofs}),
                 old22_confirmed=sum(q["id"] in old and q["status"]=="BOUNDED_CONFLICT" for q in output))
    save(OUT/"B_summary.json",summary)
    print(jdump(summary))


if __name__=="__main__":
    main()
