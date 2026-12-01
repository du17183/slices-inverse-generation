"""Independent, bounded geometry counterfactuals from labeled CIF anchors."""
from collections import Counter,defaultdict
import hashlib
import warnings

import numpy as np
import spglib
from pymatgen.core import Structure
from scipy.optimize import linear_sum_assignment
from slices.core import SLICES

from orbit_dataset import ds_record,standard_info
from p20_common import OUT,actual_encoder,direct_graph,gkeys,jdump,old_orbits,read,save,stable_number,store
from geometry_groups import geometry
from periodic_relation import check_witness,relation


def norm_sites(s):
    _,_,_,dist=s.get_neighbor_list(10.)
    if not len(dist):
        return np.inf
    return float(min(dist))


def choose(data):
    systems=defaultdict(list)
    ordered=sorted(data,key=lambda r:hashlib.sha256(("p20-example:"+r["structure_id"]).encode()).hexdigest())
    for r in ordered:
        if r["status"]!="PASS" or not r["complete_view"] or r["sg"]!=r["loose_sg"]:
            continue
        group=r["crystal_system"]
        if len(systems[group])>=3:
            continue
        s=Structure.from_dict(r["encoding_cell"])
        if norm_sites(s)>=.50:
            systems[group].append(r)
    return [r for _,rs in sorted(systems.items()) for r in rs]


def shape(s,ops,rng):
    g=s.lattice.metric_tensor
    a=rng.normal(size=(3,3))
    symmetric=(a+a.T)/2.
    inv=np.mean(np.swapaxes(ops,1,2)@symmetric@ops,axis=0)
    direction=inv-np.sum(g*inv)/np.sum(g*g)*g
    if np.linalg.norm(direction)<1e-10:
        raise ValueError("NO_ANISOTROPIC_METRIC_FREEDOM")
    changed=g+(.18*np.linalg.norm(g)/np.linalg.norm(direction))*direction
    if not np.linalg.eigvalsh(changed).min()>1e-6:
        raise ValueError("NON_POSITIVE_METRIC")
    changed *= (np.linalg.det(g)/np.linalg.det(changed))**(1/3)
    return Structure(np.linalg.cholesky(changed),s.species,s.frac_coords)


def coordinates(s,rotations,translations,rng):
    labels=np.array([str(x) for x in s.species])
    x=s.frac_coords
    mappings=[]
    for r,t in zip(rotations,translations,strict=True):
        transformed=x@r.T+t
        match=s.lattice.get_all_distances(transformed,x)
        match[labels[:,None]!=labels[None,:]]=1e9
        i,j=linear_sum_assignment(match)
        if match[i,j].max()>2e-6:
            raise ValueError("NO_EXACT_SITE_OPERATION_MAP")
        mappings.append(j)
    z=rng.normal(size=x.shape)@np.linalg.inv(s.lattice.matrix)
    projected=np.einsum("sij,snj->sni",np.linalg.inv(rotations),z[np.asarray(mappings)]).mean(axis=0)
    projected-=projected.mean(axis=0)
    rms=float(np.sqrt(np.mean(np.sum((EMAIL_REDACTED)**2,axis=1))))
    if rms<1e-10:
        raise ValueError("NO_INTERNAL_SITE_FREEDOM")
    projected*=.20/rms
    remaining=np.max(abs(projected[mappings]-np.einsum("sij,nj->sni",rotations,projected)))
    if remaining>2e-7:
        raise ValueError("GROUP_AVERAGE_FAILED")
    return Structure(s.lattice,s.species,x+projected)


def label_pattern(std):
    info=standard_info(std)
    return sorted((r["element"],r["multiplicity"],r["letters"],r["site_symmetry"]) for r in info["groups"])


def record(s,d,std,source):
    groups=Counter(map(int,d.crystallographic_orbits))
    return dict(structure_id=source,encoding_cell=s.as_dict(),sg=int(d.number),
                standard_cell=std.as_dict(),orbit_sizes=sorted(groups.values()),label_profile=label_pattern(std))


def trial(row,s,kind,variant,encoder,folder):
    ident=dict(anchor=row["structure_id"],cif_index=row["cif_index"],group=row["sg"],system=row["crystal_system"],perturbation=kind)
    dist=norm_sites(variant)
    if dist<.50:
        return dict(**ident,status="FAIL_NEAR_COLLISION",min_distance_A=dist)
    a,g0,g0s,t0,e0=actual_encoder(s,encoder)
    b,g1,g1s,t1,e1=actual_encoder(variant,encoder)
    if g0s is None or g1s is None or e0 or e1:
        return dict(**ident,status="FAIL_ENCODING",error=jdump([e0,e1]))
    native,w=relation(g0,g1,budget=3500,seconds=2.)
    text,wt=relation(g0s,g1s,budget=3500,seconds=2.)
    gs=[stable_number(b,tol) for tol in (.01,.05)]
    if native!="EQUIVALENT" or text!="EQUIVALENT" or gs!=[row["sg"]]*2 or g1.space_group!=row["sg"]:
        return dict(**ident,status="FAIL_GZS",native=native,serialized=text,SG_pair=gs,
                    n_edges_a=len(gkeys(g0)),n_edges_b=len(gkeys(g1)),native_prefix=g1.space_group)
    d0,std0,_=ds_record(a)
    d1,std1,_=ds_record(b)
    r0=record(a,d0,std0,row["structure_id"])
    r1=record(b,d1,std1,"perturbed:"+row["structure_id"])
    geo=geometry(r0,r1,w)
    equal_O=r0["label_profile"]==r1["label_profile"] and d0.hall_number==d1.hall_number
    gram_change=float(np.linalg.norm(a.lattice.metric_tensor-b.lattice.metric_tensor)/np.linalg.norm(a.lattice.metric_tensor))
    relative_volume=abs(b.volume/a.volume-1)
    row_result=dict(**ident,status="CERTIFIED_NON_EQUIVALENT" if not geo["species_matcher_no_scale"] else "MATCHER_SAME",
         geometry_equiv=geo["similarity"],wyckoff_identical=equal_O,relative_gram_change=gram_change,
         relative_volume_change=relative_volume,min_distance_A=dist,scale_invariant_match=geo["species_matcher_scale"],
         n_edges_a=len(gkeys(g0)),n_edges_b=len(gkeys(g1)),GZSOMV_retained=bool(equal_O and gram_change<=1e-8 and relative_volume<=1e-8),
         a_volume=a.volume,b_volume=b.volume,geometry_rms_A=geo["fractional_site_RMS_A"])
    if row_result["status"]=="CERTIFIED_NON_EQUIVALENT":
        out=folder/(row["structure_id"]+"_"+kind)
        out.mkdir()
        a.to(filename=str(out/"anchor_encoding_cell.cif"))
        b.to(filename=str(out/"counterfactual_encoding_cell.cif"))
        save(out/"certificate.json",dict(**row_result,old_text=t0,new_text=t1,witness_native=w,witness_text=wt,
                                        anchor_cif_sha=row["cif_sha256"],geometry=geo,kind="CONSTRUCTED_NOT_INDEPENDENT_CIF"))
        row_result["certificate"]=str(out.relative_to(OUT))
    return row_result


def main():
    warnings.filterwarnings("ignore")
    all_=old_orbits()
    picks=choose(all_)
    save(OUT/"constructive_anchor_ids.json",[r["structure_id"] for r in picks])
    root=OUT/"multimodal_geometry_examples"/"constructed"
    root.mkdir()
    encoder=SLICES(graph_method="econnn",relax_model="none")
    observed=[]
    for row in picks:
        structure=Structure.from_dict(row["encoding_cell"])
        r=np.asarray(row["encoding_symmetry"]["operations"]["rotations"])
        t=np.asarray(row["encoding_symmetry"]["operations"]["translations"])
        rng=np.random.default_rng(200810+row["cif_index"])
        for mode in ("U","M","X"):
            try:
                if mode=="U":
                    s=Structure(structure.lattice.matrix*1.08,structure.species,structure.frac_coords)
                elif mode=="M":
                    s=shape(structure,r,rng)
                else:
                    s=coordinates(structure,r,t,rng)
                observed.append(trial(row,structure,mode,s,encoder,root))
            except (ValueError,ArithmeticError,RuntimeError,LookupError) as e:
                observed.append(dict(anchor=row["structure_id"],perturbation=mode,system=row["crystal_system"],
                                     status="UNAVAILABLE",reason=f"{type(e).__name__}: {e}"))
    store(OUT/"constructive_geometry_controls.csv",observed)
    support=[q for q in observed if q["status"]=="CERTIFIED_NON_EQUIVALENT"]
    counts={}
    for mode in ("U","M","X"):
        rows=[r for r in observed if r["perturbation"]==mode]
        counts[mode]=dict(status=Counter(r["status"] for r in rows),reason=Counter(r["reason"] for r in rows if r.get("reason")))
    conditional=[]
    real=read(OUT/"B_summary.json")
    for cond in ("G","GZ","GZC","GZS","GZSO","GZSM","GZSV","GZSOMV"):
        stem=cond if cond in real["conditions"] else "GZS"
        registry=real["conditions"][stem]["real"]
        passed=[r for r in support if not("O" in cond and not r["wyckoff_identical"])
                  and not("M" in cond and r["relative_gram_change"]>1e-8)
                  and not("V" in cond and r["relative_volume_change"]>1e-8)]
        conditional.append(dict(condition=cond,real_repeated_groups=registry["repeated_groups"],
             possible_geometry_pairs_constructed=len(passed),different_internal_fixed_cell=sum(r["perturbation"]=="X" for r in passed),
             variants=jdump([r["anchor"]+":"+r["perturbation"] for r in passed]),
             inference="CONSTRUCTIVE_NON_INJECTIVITY_ONLY" if passed else "NO_CERTIFIED_CONSTRUCTION"))
    store(OUT/"condition_sufficiency.csv",conditional)
    save(OUT/"C_summary.json",dict(n_anchors=len(picks),trials=len(observed),passed=len(support),by_perturbation=counts,
        geometry_classes=Counter(r["geometry_equiv"] for r in support),full_O_M_V_examples=[r for r in support if r["GZSOMV_retained"]],
        conditional=conditional))
    print("P2.0 C",len(picks),len(observed),len(support),counts,flush=True)


if __name__=="__main__":
    main()
