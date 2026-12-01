"""CIF-disjoint calibration, legacy reproduction and replayable bounded proofs."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from functools import lru_cache
import hashlib
import json
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import recover as p21_recover
from objective import Calibration,degree_bin,environment,nominal
from p21_common import degree,direct_graph,graph_from_edges,gkeys,neighbors,slot_keys,vectors
from p20_common import old_orbits
from p22_data import arm_data,calibration as legacy_calibration,cohort,geometry
from p23_common import OUT,P20,P22,manifest,read,rows,save,sha,store,verified,jdump
from periodic_relation import relation
from certify import detect,validate,witness
from verify import check_toys

STRATEGIES=("C0","C1","C2","C3","C4")
SYSTEMS=("cubic","hexagonal","monoclinic","orthorhombic","tetragonal","triclinic","trigonal")
MODELS={}
CALDATA=None
CONFLICT_OUT=OUT/"conflict_certificates"
WITNESSES=OUT/"positive_witnesses"


def rank(id):
    return hashlib.sha256(("p23-split-v1:"+id).encode()).hexdigest()


def chemistry(s):
    return tuple(sorted(set(x.symbol for x in s.species)))


def lock_dataset():
    buckets={r["structure_id"]:r for r in rows(verified(P20,"results/p20/periodic_graph_groups.csv"))}
    dataset=old_orbits()
    all_byid={r["structure_id"]:r for r in dataset}
    legacy_indices={r["reference_index"] for r in manifest().values() if r["stage"]=="original"}
    legacy=[r for r in dataset if r["cif_index"] in legacy_indices]
    assert len(legacy)==20
    occupied={buckets[r["structure_id"]]["isolation_bucket"] for r in legacy}
    occupied_chem={tuple(sorted(dict(r["composition"]))) for r in legacy}
    taken_legacy=set(occupied)
    oldchem=set(occupied_chem)
    bad=Counter()
    cohorts={}
    exports=OUT/"cohort_source"
    exports.mkdir()
    source=read(verified(P20,"results/p20/A_summary.json"))
    assert len(source["stages"])
    from p19_common import CIFS
    raw=read(CIFS)
    cohort=[
        ("heldout",{system:2 if system=="cubic" else 3 for system in SYSTEMS}),
        ("validation",{system:4 for system in SYSTEMS}),
        ("calibration",{system:16 for system in SYSTEMS}),
    ]
    for split,quota in cohort:
        for system,count in quota.items():
            used=0
            pool=sorted([r for r in dataset if r["crystal_system"]==system],
                        key=lambda r:rank(r["structure_id"]))
            for r in pool:
                if used>=count:
                    break
                id=r["structure_id"]
                gs=buckets[id]
                chem=tuple(sorted(dict(r["composition"])))
                if gs["isolation_bucket"] in occupied or chem in occupied_chem:
                    continue
                if r["status"]!="PASS" or not r["complete_view"] or r["sg"]!=r["loose_sg"]:
                    bad["incomplete_or_symprec_disagreement"]+=1
                    continue
                s=Structure.from_dict(r["encoding_cell"])
                try:
                    if s.volume/len(s)<2. or min(neighbors(s,10.).values(),default=0.)<.50:
                        raise ValueError("not eligible geometry")
                    nominal([x.symbol for x in s.species])
                    g=direct_graph(s)
                    realized=graph_from_edges(r["symbols"],r["edges"])
                    assert gkeys(g)==gkeys(realized)
                except (ArithmeticError,ValueError,RuntimeError,AssertionError):
                    bad["no_bound_geometry_asset"]+=1
                    continue
                raw_text=raw[r["cif_index"]]["cif"]
                if hashlib.sha256(raw_text.encode()).hexdigest()!=r["cif_sha256"]:
                    raise ValueError(f"source CIF SHA mismatch {id}")
                (exports/(id+".cif")).write_text(raw_text)
                save(exports/(id+".json"),dict(encoding_cell=r["encoding_cell"],source_slices=r["text"],
                        species=r["symbols"],edges=r["edges"],source_cif_sha=r["cif_sha256"],
                        source_id=id,original_database_ref=r["source_cif"],space_group=r["sg"],crystal_system=system))
                cohorts[id]=dict(id=id,subset=split,cif_index=r["cif_index"],source_sha=r["cif_sha256"],
                      site_geometry_sha=sha(exports/(id+".json")),space_group=r["sg"],crystal_system=system,
                      composition=jdump(r["composition"]),element_set=jdump(chem),G_cluster=gs["G_cluster"],
                      isolation_bucket=gs["isolation_bucket"],source_CIF=f"cohort_source/{id}.cif",
                      encoding_asset=f"cohort_source/{id}.json",n_atoms=len(s),n_undirected_edges=len(gkeys(g)))
                occupied.add(gs["isolation_bucket"])
                occupied_chem.add(chem)
                used+=1
    assert not taken_legacy.intersection(q["isolation_bucket"] for q in cohorts.values())
    assert not oldchem.intersection(tuple(json.loads(q["element_set"])) for q in cohorts.values())
    store(OUT/"calibration_dataset.csv",list(cohorts.values()))
    save(OUT/"cohort_selection.json",dict(splits=Counter(q["subset"] for q in cohorts.values()),
             rejected=bad,legacy_isolation_buckets=sorted(taken_legacy),legacy_chemistry=sorted(oldchem)))
    return cohorts


def collect(data):
    values=defaultdict(lambda:defaultdict(list))
    nnear={}
    for row in data:
        cid=row["id"]
        p=read(OUT/row["encoding_asset"])
        s=Structure.from_dict(p["encoding_cell"])
        g=graph_from_edges(p["species"],p["edges"])
        es=list(slot_keys(g))
        ds=np.linalg.norm(vectors(es,s.frac_coords,s.lattice.matrix),axis=1)
        d=degree(g)
        r=nominal(g.symbols)
        for edge,dist in zip(es,ds,strict=True):
            i,j,_=edge
            local,pair=environment(g.symbols,d,edge)
            for level,k in (("LOCAL",local),("PAIR",pair),("GLOBAL",())):
                values[level,k][cid].append(dist/(r[i]+r[j]))
        nnear[cid]=[dist/(r[i]+r[j]) for (i,j,_),dist in neighbors(s,4.).items()]
    return values,nnear


def fit_models(cohorts):
    global MODELS
    sample=[q for q in cohorts.values() if q["subset"]=="calibration"]
    data,near=collect(sample)
    collision=min(.70,.80*np.mean([np.quantile(v,.01) for v in near.values() if v]))
    models={}
    out=[]
    for k in STRATEGIES[1:]:
        st={}
        for (level,key),vv in data.items():
            if level not in {"C1":("PAIR",),"C2":("LOCAL",),"C3":("LOCAL",),"C4":("PAIR","LOCAL","GLOBAL")}[k]:
                continue
            n=sum(len(v) for v in vv.values())
            if k in ("C3","C4") and (len(vv)<4 or n<12):
                continue
            q=np.array([np.quantile(v,(.05,.95)) for v in vv.values()])
            lo,hi=(np.quantile(q[:,0],.10),np.quantile(q[:,1],.90)) if k=="C4" else q.mean(axis=0)
            margin={"LOCAL":.12,"PAIR":.18,"GLOBAL":.30}[level]
            info=(max(.20,lo-margin),hi+margin,level,len(vv),n)
            st[level,key]=info
            out.append(dict(strategy=k,level=level,key=jdump(key),lower_ratio=info[0],
                            upper_ratio=info[1],cifs=len(vv),edges=n,from_calibration=True))
        models[k]=(st,collision)
    MODELS=models
    store(OUT/"calibrated_intervals.csv",out)
    save(OUT/"calibration_model_identity.json",dict(source="CALIBRATION_ONLY",collision_ratio=collision,
        source_ids=[q["id"] for q in sample],interval_sha=sha(OUT/"calibrated_intervals.csv"),
        legacy_A_CIF02_key_independence=True))


def get_bands(key, g, es, omit=None):
    if key=="C0":
        base=Calibration(*p21_recover.COMMON,omit=omit)
        return base.estimate(g.symbols,degree(g),es),base.collision_ratio
    model,ratio=MODELS[key]
    d=degree(g)
    r=nominal(g.symbols)
    result=[]
    for e in es:
        i,j,_=e
        local,pair=environment(g.symbols,d,e)
        band=None
        for tier,name in (("LOCAL",local),("PAIR",pair),("GLOBAL",())):
            info=model.get((tier,name))
            if info is not None:
                lo,hi,source,k,n=info
                band=(lo*(r[i]+r[j]),hi*(r[i]+r[j]),source,k,n,1.)
                break
        result.append(band)
    return result,ratio


def evaluate(args):
    row,kind,mode=args
    id=row["id"]
    old=kind=="legacy"
    if old:
        s=geometry(id,"original")
        g=direct_graph(s)
        source=manifest()[id+"-original"]["text"]
        sg=int(SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_space_group_number())
        sys=row["crystal_system"]
    else:
        p=read(OUT/row["encoding_asset"])
        s=Structure.from_dict(p["encoding_cell"])
        g=graph_from_edges(p["species"],p["edges"])
        source=p["source_slices"]
        sg=p["space_group"]
        sys=p["crystal_system"]
    es=list(slot_keys(g))
    vals,ratio=get_bands(mode,g,es,omit=id if old and mode=="C0" else None)
    if any(v is None for v in vals):
        misses=[e for e,v in zip(es,vals,strict=True) if v is None]
        return dict(id=id,strategy=mode,subset=kind,status="UNKNOWN",reason="UNSUPPORTED_BANDS",
             system=sys,sg=sg,edge_n=len(es),missing_bands=len(misses),missing_keys=jdump(misses))
    ds=np.linalg.norm(vectors(es,s.frac_coords,s.lattice.matrix),axis=1)
    violations=[(idx,e,float(d),b[:2],b[2]) for idx,(e,d,b) in enumerate(zip(es,ds,vals,strict=True))
                if d<b[0]-.02 or d>b[1]+.02]
    w=witness(s,s,g,es,vals,ratio,sys,sg)
    edges=[(*e,b[0],b[1]) for e,b in zip(es,vals,strict=True)]
    proofs=detect(s,edges,ratio)
    for p in proofs:
        validate(p,s,edges,ratio)
    if proofs and w:
        raise RuntimeError("simultaneous FOUND and conflict")
    status="FOUND" if w else "BOUNDED_CONFLICT" if proofs else "UNKNOWN"
    reason="WITNESS" if w else "BOUND_PROOF" if proofs else "TARGET_INTERVAL" if violations else "GEOMETRY_OR_SYMMETRY_GUARD"
    q=dict(id=id,strategy=mode,subset=kind,status=status,reason=reason,system=sys,sg=sg,
        edge_n=len(es),missing_bands=0,violated_bands=len(violations),violations=jdump(violations),
        applied_levels=jdump(Counter(b[2] for b in vals)),num_proofs=len(proofs),native_topology_witness=True)
    if mode=="C4" and w:
        loc=WITNESSES/(kind+"_"+id)
        s.to(filename=str(loc.with_suffix(".cif")))
        save(loc.with_suffix(".json"),dict(**w,source_slices=source))
        q.update(witness=str(loc.with_suffix(".json").relative_to(OUT)),cif=str(loc.with_suffix(".cif").relative_to(OUT)),
                 cif_sha=sha(loc.with_suffix(".cif")))
    if proofs:
        loc=CONFLICT_OUT/(kind+"_"+mode+"_"+id+".json")
        save(loc,dict(anchor=s.as_dict(),edge_order=edges,collision_ratio=ratio,proofs=proofs,
                      valid_original_native_graph=True,reduction="EMPIRICAL_DOMAIN_ONLY",
                      source_slices=source))
        q["proof_file"]=str(loc.relative_to(OUT))
    return q


def on_old_generated(task):
    cid,method=task
    s0,_,g,es,_,_,_=arm_data(cid)
    vals,ratio=get_bands(method,g,es)
    assert all(v is not None for v in vals)
    edges=[(*e,b[0],b[1]) for e,b in zip(es,vals,strict=True)]
    proofs=detect(s0,edges,ratio)
    for p in proofs:
        validate(p,s0,edges,ratio)
    # A geometric conflict can only refute the frozen domain of the bound set.
    row=dict(id=cid,strategy=method,proof_count=len(proofs),
             proof_types=jdump(Counter(p["kind"] for p in proofs)),bounded_conflict=bool(proofs))
    if proofs and method=="C4":
        dst=CONFLICT_OUT/("generated_"+method+"_"+cid+".json")
        save(dst,dict(anchor=s0.as_dict(),edge_order=edges,collision_ratio=ratio,proofs=proofs,
            source_slices=manifest()[cid+"-S0"]["text"]))
        row["proof_file"]=str(dst.relative_to(OUT))
    return row


def counts(data):
    return {k:dict(Counter(q["status"] for q in data if q["strategy"]==k)) for k in STRATEGIES}


def main():
    warnings.filterwarnings("ignore")
    check_toys()
    legacy_calibration()
    cohorts=lock_dataset()
    fit_models(cohorts)
    CONFLICT_OUT.mkdir()
    WITNESSES.mkdir()
    ids,focus,old,controls=cohort()
    datasets={}
    for k in ("legacy","validation","heldout"):
        sample=[q for q in cohorts.values() if q["subset"]==k]
        if k=="legacy":
            sample=[dict(id=cid,crystal_system=manifest()[cid+"-original"]["target_system"]) for cid in controls]
        with ProcessPoolExecutor(max_workers=10) as pool:
            result=list(pool.map(evaluate,[(q,k,m) for q in sample for m in STRATEGIES],chunksize=1))
        datasets[k]=counts(result)
        file={"legacy":"legacy_unknown_and_loo.csv","validation":"certificate_validation.csv","heldout":"heldout_test.csv"}[k]
        store(OUT/file,result)
        print(k,datasets[k],flush=True)
    fixed=[(cid,m) for cid in ids if cid not in controls for m in ("C0","C4")]
    with ProcessPoolExecutor(max_workers=10) as pool:
        proofs=list(pool.map(on_old_generated,fixed,chunksize=1))
    store(OUT/"generated_bounded_certificate_coverage.csv",proofs)
    gen={m:sum(q["bounded_conflict"] for q in proofs if q["strategy"]==m) for m in ("C0","C4")}
    assert gen["C0"]==49
    primary=datasets["heldout"]["C4"]
    gate=primary.get("FOUND")==20 and primary.get("BOUNDED_CONFLICT",0)==0 and gen["C4"]>=1
    result=dict(counts=datasets,cohorts=Counter(q["subset"] for q in cohorts.values()),
            heldout_gate=gate,primary="C4",generated_conflicts=gen,verified_synthetic_units=2)
    save(OUT/"A_summary.json",result)
    print(jdump(result),flush=True)


if __name__=="__main__":
    main()
