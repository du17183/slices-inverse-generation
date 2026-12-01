"""Budgeted local periodic proposals, with the pinned native acceptance readout."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import sys
import time
import traceback
import warnings

import numpy as np
from pymatgen.core import Structure

from econn_exact import Competition,K,directional
from native_updates import setup,state,geometry_gate,forces_guard,plain
from objective import Energy
from p21_common import gkeys
from p22_data import calibration,cohort
from p24_common import OUT,P23,read,rows,save,sha,store,verified,jdump,manifest
from periodic_graph_validator import edge_key
from physical_diagnostics import physical

ARMS=("G0","G1","G2","G3","G4")
MODES=("P1","P2","P3","P4")
AMPS=(.005,.010,.020,.050)
GLOBAL_AMPS=tuple(np.linspace(.003125,.05,16))


def variant_ranks(cid):
    return hashlib.sha256(("p24-site:"+cid).encode()).hexdigest()


def choices():
    idset,focus,_,controls=cohort()
    route=rows(verified(P23,"results/p23/routing_efficiency.csv"))
    valid={q["id"]:q["status_initial"] for q in route}
    result={"focus":[(cid,"R3","focus") for cid in focus],
            "positive":[(cid,"original","positive") for cid in controls]}
    result["stratified"]=[]
    for panel,status,n in (("found","FOUND",12),("conflict","BOUNDED_CONFLICT",44),("unknown","UNKNOWN",8)):
        ids=sorted((cid for cid,q in valid.items() if q==status and (panel!="conflict" or cid not in controls)),key=variant_ranks)
        result["stratified"] += [(i,"S0",panel) for i in ids[:n]]
    result["degenerate"]=[(cid,"S0","DEGENERATE") for cid,q in valid.items() if q=="DEGENERATE"]
    assert len(result["focus"])==10 and len(result["positive"])==20 and len(result["stratified"])==64
    assert len(result["degenerate"])==14
    return result


def opposite(edge):
    i,j,n=edge
    return j,i,tuple(-t for t in n)


def vector(s,edge):
    i,j,n=edge
    return (s.frac_coords[j]-s.frac_coords[i]+np.asarray(n))@s.lattice.matrix


def catalogue(s,g,initial):
    target=gkeys(g)
    hits=initial["hits"]
    miss=target-hits
    scales=initial["scale"]
    i,j,n,d,w,k,r=directional(s)
    taken={(int(a),int(b),tuple(t)):(float(dist),float(scr),bool(accepted)) for a,b,t,dist,scr,accepted in zip(i,j,n,d,w,k,strict=True)}
    adjacency=defaultdict(list)
    for e,(dist,scr,accept) in taken.items():
        a,b,t=e
        if edge_key(a,b,t) in target:
            continue
        cut=min(10.,K*max(scales[a],scales[b]))
        got=edge_key(a,b,t) in initial["false"]
        if not (got or abs(dist-cut)<=.35):
            continue
        adjacency[a].append((e,dist,scr,got,dist-cut,accept))
    source=miss or target
    def margin(e):
        a,b,_=e
        return np.linalg.norm(vector(s,e))-min(10.,K*max(scales[a],scales[b]))
    missing=[]
    competition=[]
    for e in sorted(source):
        i,j,n=e
        if e in miss:
            missing.append(dict(edge=e,distance_A=np.linalg.norm(vector(s,e)),gap_A=margin(e),
                         selected_direction_i=taken.get(e,(None,None,False))[2],
                         selected_direction_j=taken.get(opposite(e),(None,None,False))[2],
                         score_i=taken.get(e,(None,None,False))[1],
                         score_j=taken.get(opposite(e),(None,None,False))[1],
                         recovered_adjacent=sorted(h for h in hits if set(h[:2]).intersection(e[:2]))))
        for a in set(e[:2]):
            for c,dist,w,got,gap,direction in adjacency[a]:
                competition.append(dict(target_edge=e,center=a,competitor=c,competitor_distance_A=dist,
                       weight_at_center=w,selected_either_endpoint=got,selected_at_center=direction,
                       threshold_margin_A=gap,competing_species=s[c[1]].specie.symbol))
    focal=min(source,key=lambda e:(e[0]==e[1],abs(margin(e)),e))
    e1,e2=focal[:2]
    options=adjacency[e1]+(adjacency[e2] if e2!=e1 else [])
    c=min(options,key=lambda q:(not q[3],q[0][0]==q[0][1],abs(q[4]),q[0]))[0] if options else None
    if c and c[0]==e2 and e1!=e2:
        focal=opposite(focal)
    return focal,c,missing,competition


def atomic_move(s,edge,sign):
    shifts=np.zeros_like(s.frac_coords)
    if edge is None:
        return shifts
    i,j,_=edge
    if i==j:
        return shifts
    v=vector(s,edge)
    d=np.linalg.norm(v)
    if d<1e-12:
        return shifts
    # Sign + is separation of the indicated image; sign - approaches it.
    if j!=0:
        shifts[j]=sign*v/d
    elif i!=0:
        shifts[i]=-sign*v/d
    return shifts


def modes(s,focal,comp,hits):
    a=atomic_move(s,focal,-1.)
    b=atomic_move(s,comp,+1.)
    joint=a+b
    coherent=joint.copy()
    changed=set(np.where(np.linalg.norm(joint,axis=1)>1e-12)[0])
    # At most one additional same-cell DOF; the copy reduces relative displacement along a chosen existing edge.
    bridges=sorted((i,j,k) for i,j,k in hits if i!=j and (i in changed) != (j in changed))
    for i,j,_ in bridges:
        u,v=(i,j) if i in changed else (j,i)
        if v:
            coherent[v]=.5*joint[u]
            break
    return {"P1":a,"P2":b,"P3":joint,"P4":coherent}


def objective(arm,owner,target,base):
    edge=4. if arm=="G1" else 0.
    coll=12. if arm=="G1" else None
    comp=Competition(target,base["shell"],base["scale"]) if arm in ("G1","G2") else None
    def loss(x,L):
        e,grad,*_=owner.compute(x,L,edge,coll)
        if comp:
            v,c=comp.loss(x,L)
            e+=4*v
            grad+=4*c
        return float(e),grad
    return loss


def create(s,g,owner,arm,x0,base,focal,comp):
    L=s.lattice.matrix
    inv=np.linalg.inv(L)
    if arm in ("G3","G4"):
        keys=modes(s,focal,comp,base["hits"])
        stages=[(m,d,direction) for m,direction in keys.items() for d in AMPS]
        old_loss=fn=None
        evaluations=0
    else:
        fn=objective(arm,owner,gkeys(g),base)
        old_loss,grad=fn(x0,L)
        direction=-grad@inv.T
        direction[0]=0.
        stages=[("GLOBAL",float(d),direction) for d in GLOBAL_AMPS]
        evaluations=1
    for m,a,v in stages:
        norm=max(np.linalg.norm(v,axis=1))
        delta=a*v/max(norm,1e-15)
        move=np.flatnonzero(np.linalg.norm(delta,axis=1)>1e-13).tolist()
        x=x0+delta@inv
        geometric=Structure(L,s.species,x)
        opt=None
        if fn is not None:
            opt=fn(x,L)[0]
        yield geometric,delta,dict(mode=m,step_A=a,move_atoms=move,proposal_loss=opt,
                                   initial_loss=old_loss,proposal_goal_calls=int(fn is not None),
                                   initial_goal_calls=evaluations)


def fit(inputs,arm,base,ref,focal,comp):
    t=time.perf_counter()
    s,g,es,terms,bands,ratio,sy,control=inputs
    owner=Energy(s.species,es,terms,bands,ratio)
    initial_x=s.frac_coords
    pool=[]
    trace=[]
    common=set(base["shell"])
    for idx,(geom,delta,meta) in enumerate(create(s,g,owner,arm,initial_x,base,focal,comp),1):
        entry=dict(index=idx,arm=arm,**meta,accepted=False,raw_target_gain=None,
                   lost_existing_source=None,false_add=None,false_remove=None,physical_attempt=False,
                   trial_relation="UNAVAILABLE",native_candidate_calls=1)
        try:
            q,_=state(geom,g,owner,sy,control)
            common.update(q["shell"])
            lost=base["hits"]-q["hits"]
            raw=q["hits"]-base["hits"]
            wrong=q["false"]-base["false"]
            gone=base["false"]-q["false"]
            why=geometry_gate(base,q,control)
            reason=why if why else None
            n=len(base["shell"]|q["shell"]|base["false"]|q["false"])
            entry.update(raw_target_gain=len(raw),lost_existing_source=len(lost),false_add=len(wrong),
                false_remove=len(gone),net_target_gain=len(q["hits"])-len(base["hits"]),
                raw_target_edges=jdump(sorted(raw)),lost_target_edges=jdump(sorted(lost)),
                new_false_edges=jdump(sorted(wrong)),gone_false_edges=jdump(sorted(gone)),
                trial_relation=q["relation"],trial_recall=q["recall"],
                trial_nonedge_rate=len(q["false"])/n if n else 0.,comparison_universe=n,
                trial_min_A=q["min_distance_A"],trial_contacts=q["contact_count"],
                trial_sg=q["sg"],trial_system=q["crystal_system"])
            if reason is None and not meta["move_atoms"]:
                reason="NO_MOVABLE_DIRECTION"
            if reason is None and arm in ("G2","G4") and lost:
                reason="TARGET_LOSS"
            if reason is None and arm=="G2" and len(q["false"])>len(base["false"]):
                reason="NONEDGE_COUNT_INCREASE"
            if reason is None and arm in ("G3","G4") and wrong:
                reason="NEW_NONEDGE"
            if reason is None and arm in ("G2","G3","G4") and (len(q["hits"])<len(base["hits"]) or
               (len(q["hits"])==len(base["hits"]) and len(q["false"])>=len(base["false"]))):
                reason="NO_NET_GRAPH_GAIN"
            if reason is None and arm in ("G0","G1","G2") and not meta["proposal_loss"]<meta["initial_loss"]-1e-12:
                reason="NO_OBJECTIVE_DESCENT"
            if reason:
                entry["decision"]=reason
            else:
                entry["decision"]="GEOMETRY_GRAPH_ELIGIBLE"
                if arm in ("G0","G1"):
                    key=(meta["proposal_loss"],idx)
                else:
                    key=(-len(q["hits"]),len(q["false"]),q["relation"]!="EQUIVALENT",meta["step_A"],idx)
                pool.append((key,entry,geom,q))
        except (ValueError,ArithmeticError,AssertionError) as exc:
            entry["error"]=repr(exc)
            entry["decision"]="NUMERIC_OR_GRAPH_FAILURE"
        trace.append(entry)
    assert len(trace)==16
    ordered=sorted(pool,key=lambda item:item[0])
    final=s
    score=base
    final_energy=ref
    accepted=None
    calls=0
    for rank,(_,entry,point,q) in enumerate(ordered):
        if rank>=2 or accepted:
            entry["decision"]="UNTESTED_SELECTION_CAP"
            continue
        if ref.get("OAMS_MaxF_eV_A") is None or ref.get("OAML_energy_eV_atom") is None:
            entry["decision"]="MLIP_REFERENCE_MISSING"
            continue
        measured=physical(point)
        calls+=1
        reason,df,de=forces_guard(measured,(ref,))
        entry.update(physical_attempt=True,delta_MaxF_eV_A=df,delta_E_eV_atom=de,
                     OAMS_MaxF=measured.get("OAMS_MaxF_eV_A"),OAML_E=measured.get("OAML_energy_eV_atom"))
        if reason:
            entry["decision"]=reason
            continue
        entry["decision"]="ACCEPTED"
        entry["accepted"]=True
        final=point
        score=q
        final_energy=measured
        accepted=entry
    count=len(trace)
    missing_quality,df,de=forces_guard(final_energy,(ref,))
    score_pass=missing_quality is None and geometry_gate(base,score,control) is None
    report=dict(arm=arm,status="OK",initial_full=base["relation"]=="EQUIVALENT",
        full=score["relation"]=="EQUIVALENT",native_calls=count,
        goal_calls=(1+count if arm in ("G0","G1","G2") else 0),iterations=1,
        accepted=int(accepted is not None),wall_s=time.perf_counter()-t,mlip_calls=calls,
        recall_before=base["recall"],recall=score["recall"],precision_before=base["precision"],precision=score["precision"],
        F1_before=base["F1"],F1=score["F1"],false_before=len(base["false"]),false_after=len(score["false"]),
        lost_source_final=len(base["hits"]-score["hits"]),new_false_final=len(score["false"]-base["false"]),
        quality_guard_pass=score_pass,min_distance_before=base["min_distance_A"],min_distance_A=score["min_distance_A"],
        contacts_before=base["contact_count"],contacts_after=score["contact_count"],
        sg_before=base["sg"],sg_after=score["sg"],system_before=base["crystal_system"],system_after=score["crystal_system"],
        crystal_target=sy,crystal_hit=score["crystal_system"]==sy,termination="FINITE_GRID_EXHAUSTED",
        volume_relative_change=0.,reference_force=ref.get("OAMS_MaxF_eV_A"),force=final_energy.get("OAMS_MaxF_eV_A"),
        reference_energy=ref.get("OAML_energy_eV_atom"),energy=final_energy.get("OAML_energy_eV_atom"),
        delta_force=df,delta_energy=de,proof=score.get("certificate"),graph_relation=score["relation"],
        resulting_rank=score["periodic_rank"],resulting_components=score["components"],chosen_update=accepted and accepted["index"],
        chosen_mode=accepted and accepted["mode"],chosen_amplitude_A=accepted and accepted["step_A"])
    return report,final.as_dict(),trace,common


def one(row):
    cid,start,panel=row
    identity=dict(id=cid,start=start,panel=panel,case=panel+"_"+cid)
    try:
        inputs=setup(cid,start)
        s,g,es,terms,bands,ratio,sy,control=inputs
        t=time.perf_counter()
        owner=Energy(s.species,es,terms,bands,ratio)
        base,_=state(s,g,owner,sy,control)
        focal,comp,missing,possible=catalogue(s,g,base)
        reference=physical(s)
        in_state=dict(**identity,graph_source=sorted(gkeys(g)),source_slices=manifest()[
            cid+("-original" if start=="original" else "-S0")]["text"],base_structure=s.as_dict(),
            native_initial=dict(relation=base["relation"],graph_initial=sorted(base["edge_set"]),recall=base["recall"],
                                dropped=sorted(gkeys(g)-base["hits"]),extras=sorted(base["false"])),
            focal_edge=focal,competitor=comp,native_shared_initial_calls=1,preflight_seconds=time.perf_counter()-t,
            initial_nequip=reference)
        results=[]
        for a in ARMS:
            try:
                q,end,trace,common=fit(inputs,a,base,reference,focal,comp)
                results.append((dict(**identity,**q),end,trace,common))
            except Exception as exc:
                results.append((dict(**identity,arm=a,status="ERROR",error=repr(exc),
                                     traceback=traceback.format_exc()),None,[],set()))
        return identity,in_state,results,missing,possible
    except Exception as exc:
        err=dict(**identity,status="ERROR",error=repr(exc),traceback=traceback.format_exc())
        return identity,None, [(dict(**err,arm=a),None,[],set()) for a in ARMS],[],[]


def run(which):
    warnings.filterwarnings("ignore")
    assert read(OUT/"A_pilot_summary.json")["pass"]
    tests=choices()
    if which=="focus":
        save(OUT/"B_cohorts.json",tests)
    elif which=="positive":
        assert read(OUT/"B_focus_gate.json")["pass"]
        assert read(OUT/"B_cohorts.json")=={k:[list(q) for q in a] for k,a in tests.items()}
    else:
        assert read(OUT/"B_positive_gate.json")["pass"]
    calibration()
    root=OUT/(which+"_geometries")
    root.mkdir()
    output,trace,miss,compet=[],[],[],[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,(identity,source,data,missing,possible) in enumerate(pool.map(one,tests[which],chunksize=1),1):
            if source:
                save(root/(identity["id"]+"_input.json"),source)
            common={x for _,_,_,sets in data for x in sets}
            n=len(common)
            for q,end,tr,_ in data:
                if end:
                    q["nonedge_rate_before"]=q["false_before"]/n if n else 0.
                    q["nonedge_rate"]=q["false_after"]/n if n else 0.
                    q["nonedge_universe_n"]=n
                    q["source_file"]=str((root/(identity["id"]+"_input.json")).relative_to(OUT))
                    f=root/(q["id"]+"_"+q["arm"]+".json")
                    save(f,end)
                    Structure.from_dict(end).to(filename=str(f.with_suffix(".cif")))
                    q.update(endfile=str(f.relative_to(OUT)),cif=str(f.with_suffix(".cif").relative_to(OUT)),
                             end_sha=sha(f),cif_sha=sha(f.with_suffix(".cif")))
                output.append(q)
                trace.extend(dict(**identity,**t) for t in tr)
            miss.extend(dict(**identity,**v) for v in missing)
            compet.extend(dict(**identity,**v) for v in possible)
            if i%5==0:
                print(which,"completed",i,flush=True)
    save(OUT/(which+"_arms.json"),output)
    save(OUT/(which+"_trace.json"),trace)
    if miss:
        store(OUT/(which+"_missing.csv"),[to_csv(q) for q in miss])
    if compet:
        store(OUT/(which+"_competitors.csv"),[to_csv(q) for q in compet])
    passed=all(q["status"]=="OK" and q["native_calls"]==16 for q in output) and len(trace)==16*len(output)
    if which in ("focus","positive"):
        save(OUT/("B_"+which+"_gate.json"),dict(pass_=passed,**{"pass":passed},n=len(output),traces=len(trace)))
    print(which,"PASS" if passed else "FAILED",Counter(q["status"] for q in output),len(trace),flush=True)
    if not passed:
        raise RuntimeError("pilot geometry/count precondition failed")


def to_csv(q):
    return {k:jdump(v) if isinstance(v,(list,tuple,dict)) else v for k,v in q.items()}


if __name__=="__main__":
    run(sys.argv[1])
