"""Fixed-budget proposals and native EconNN two-sided update acceptance."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import time
import traceback
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import recover as p21_recover
from econn_exact import Competition,shell
from multistart import native_terms
from objective import Calibration,Energy,read_terms
from p21_common import degree,direct_graph,gkeys,neighbors,primitive_status
from p22_data import arm_data,calibration as legacy_calibration,cohort,geometry
from p23_common import OUT,manifest,read,save,sha,store
from periodic_relation import relation
from physical_diagnostics import physical

ARMS=("U0","U1","U2","U3","U4")
STEPS=(.005,.01,.02,.04,.08,.12,.20)


def sg(s,t):
    return int(SpacegroupAnalyzer(s,symprec=t,angle_tolerance=5).get_space_group_number())


def setup(cid,start):
    if start in ("R3","S0"):
        s0,_,g,es,bundle,bands,ratio=arm_data(cid)
        s=s0 if start=="S0" else geometry(cid,"R3")
        assert np.allclose(s.lattice.matrix,s0.lattice.matrix,atol=1e-8,rtol=0)
        row=manifest()[cid+"-S0"]
        return s,g,es,read_terms(bundle) if bundle else None,bands,ratio,row["target_system"],None
    s=geometry(cid,"original")
    row=manifest()[cid+"-original"]
    g=direct_graph(s)
    es,terms=native_terms(s,row["text"],g)
    cal=Calibration(*p21_recover.COMMON,omit=cid)
    bands=cal.estimate(g.symbols,degree(g),es)
    return s,g,es,terms,bands,cal.collision_ratio,row["target_system"],(sg(s,.01),sg(s,.05))


def state(s,g,owner,wanted,control_sg):
    t=time.perf_counter()
    inspected=1
    obs=p21_recover.endpoints(s,g)[0:3]
    scores,_,pred=obs
    out=dict(**scores)
    if out["min_distance_A"] is None:
        # The P2.1 graph summary used a 4 Å diagnostic shell. A sparse but
        # valid crystal can have its closest pair outside that shell.
        out["min_distance_A"]=min(neighbors(s,10.).values(),default=None)
    if pred is None:
        raise ValueError("native EconNN has no endpoint edge set")
    target=gkeys(g)
    recovered=gkeys(pred)
    scale,competitive,approx_false=shell(s,target)
    false=recovered-target
    assert false==approx_false
    hits=recovered&target
    below=owner.compute(s.frac_coords,s.lattice.matrix,0.,0.)[3]
    out.update(hits=hits,false=false,shell=competitive,scale=scale,source=g.symbols,
               edge_set=recovered,
               target_crystal=out["crystal_system"]==wanted,
               contact_count=below["n_collision"],
               original_graph_edge_coverage=len({i for e in recovered for i in e[:2]}),
               covered_sites=len({i for e in hits for i in e[:2]}),
               edge_interval_coverage=below["edge_satisfied"],
               compatible_control_sg=(sg(s,.01),sg(s,.05))==control_sg if control_sg else None,
               severe=out["min_distance_A"] is None or out["min_distance_A"]<.50 or s.volume/len(s)<2.,
               objective_probe_s=time.perf_counter()-t)
    return out,inspected


def proposal(x,initial,lattice,g,owner,radii,active,arm):
    ew=4. if arm in ("U1","U2") else 0.
    cw=12. if arm=="U2" else None
    sw=4. if arm in ("U2","U3","U4") else 0.
    enable_native=arm!="U3"
    c=Competition(gkeys(g),active,radii) if sw else None
    def f(a):
        if enable_native:
            val,grad,*_=owner.compute(a,lattice,ew,cw)
        else:
            val,grad=0.,np.zeros_like(a)
        if c:
            comp,delta=c.loss(a,lattice)
            val+=sw*comp
            grad+=sw*delta
        return float(val),grad
    initial_loss,gradient=f(x)
    gradient[0]=0.
    magnitude=np.max(abs(gradient))
    direction=gradient/max(magnitude,1e-20)
    scored=[]
    for scale in STEPS:
        q=np.clip(x-scale*direction,initial-.35,initial+.35)
        q[0]=initial[0]
        val,_=f(q)
        if not np.isfinite(val):
            raise ArithmeticError("nonfinite proposal loss")
        scored.append((val,scale,q))
    loss,step,y=min(scored,key=lambda q:(q[0],q[1]))
    improved=loss<initial_loss-1e-12
    return y if improved else x,dict(iter_budget=1,evals=1+len(scored),chosen_step=step if improved else 0.,
        loss_before=initial_loss,loss_after=loss if improved else initial_loss,
        grad_inf=magnitude,stationary=magnitude<=1e-6,no_proposal=not improved,accepted_preview=improved)


def geometry_gate(current, trial, control):
    if trial["severe"]:
        return "SEVERE_GEOMETRY"
    if trial["contact_count"]>current["contact_count"]:
        return "CONTACT_COUNT_INCREASE"
    if trial["min_distance_A"]<current["min_distance_A"]-.02:
        return "SHORTER_MIN_DISTANCE"
    if control and not trial["compatible_control_sg"]:
        return "CONTROL_SG_CHANGED"
    if current["target_crystal"] and not trial["target_crystal"]:
        return "TARGET_CRYSTAL_SYSTEM_LOST"
    return None


def forces_guard(candidate,references):
    k=("OAMS_MaxF_eV_A","OAML_energy_eV_atom")
    if any(v.get(name) is None for v in (candidate,*references) for name in k):
        return "MLIP_UNEVALUABLE",None,None
    df=max(candidate[k[0]]-r[k[0]] for r in references)
    de=max(candidate[k[1]]-r[k[1]] for r in references)
    return ("MLIP_DELTA_EXCEEDED" if df>.25 or de>.05 else None),df,de


def max_common_rate(a,b):
    common=a["shell"]|b["shell"]|a["false"]|b["false"]
    n=len(common)
    return n, len(a["false"])/n if n else 0.,len(b["false"])/n if n else 0.


def plain(s):
    return {k:v for k,v in s.items() if k not in {"source","shell","scale","false","hits","edge_set"}}


def arm_run(inputs,arm,reference_ml):
    start_clock=time.perf_counter()
    s0,g,es,terms,bands,ratio,wanted,control=inputs
    x0=s0.frac_coords
    lattice=s0.lattice.matrix
    objective=Energy(s0.species,es,terms,bands,ratio)
    current,native=state(s0,g,objective,wanted,control)
    x=x0.copy()
    initial=current
    measured_current=reference_ml
    active=set()
    trace=[]
    keeper=[]
    newly_found=0
    first=False
    for round_index in range(1,7):
        yr,algo=proposal(x,x0,lattice,g,objective,current["scale"],active|current["shell"],arm)
        new_struct=Structure(lattice,s0.species,yr)
        trial,calls=state(new_struct,g,objective,wanted,control)
        native+=calls
        compare=len(trial["hits"])-len(current["hits"])
        lost=current["hits"]-trial["hits"]
        error_change=len(trial["false"])-len(current["false"])
        n,r0,r1=max_common_rate(current,trial)
        geom=geometry_gate(current,trial,control)
        graph_gate=(not lost and error_change<=0 and (compare>0 or error_change<0))
        quality={}
        fcalls=0
        df=de=None
        gated=arm in ("U3","U4")
        if gated:
            if algo["no_proposal"]:
                result="PROPOSAL_STATIONARY" if algo["stationary"] else "NO_DESCENT_PROPOSAL"
            elif lost:
                result="REJECT_TARGET_LOSS"
            elif error_change>0:
                result="REJECT_NONEDGE_INCREASE"
            elif not graph_gate:
                result="REJECT_NO_TOPOLOGY_GAIN"
            elif geom:
                result="REJECT_"+geom
            else:
                quality=physical(new_struct)
                fcalls=int(quality.get("physical_status")!="GEOMETRIC_GUARD_BEFORE_MLIP")
                reason,df,de=forces_guard(quality,(reference_ml,measured_current))
                result="REJECT_"+reason if reason else "ACCEPT_NATIVE_PARETO"
            accept=result=="ACCEPT_NATIVE_PARETO"
        else:
            result="BASELINE_COMMIT" if not algo["no_proposal"] else "BASELINE_NO_DESCENT"
            accept=result=="BASELINE_COMMIT"
        trace.append(dict(round=round_index,**algo,accepted=accept,status=result,
                         target_before=len(current["hits"]),target_trial=len(trial["hits"]),lost_targets=len(lost),
                         target_gain=compare, false_before=len(current["false"]),false_trial=len(trial["false"]),
                         false_delta=error_change,nonedge_universe=n,nonedge_rate_before=r0,nonedge_rate_trial=r1,
                         current_relation=current["relation"],candidate_relation=trial["relation"],
                         candidate_rank=trial["periodic_rank"],candidate_components=trial["components"],
                         candidate_node_coverage=trial["original_graph_edge_coverage"],
                         candidate_min_A=trial["min_distance_A"],candidate_contact_count=trial["contact_count"],
                         candidate_crystal=trial["crystal_system"],candidate_sg=trial["sg"],
                         graph_gate=graph_gate,geometry_gate_reason=geom,mlip_gate_called=bool(fcalls),
                         delta_F_gate=df,delta_E_gate=de,candidate_OAMS_MaxF=quality.get("OAMS_MaxF_eV_A"),
                         candidate_OAML_energy=quality.get("OAML_energy_eV_atom"),native_calls=calls))
        keeper.append((round_index,trial))
        if accept:
            x=yr
            current=trial
            if quality:
                measured_current=quality
            if initial["relation"]!="EQUIVALENT" and trial["relation"]=="EQUIVALENT":
                newly_found+=1
                first=bool(first or gated)
        if arm in ("U2","U3","U4"):
            active.update(current["shell"])
    endpoint=Structure(lattice,s0.species,x)
    physical_final=physical(endpoint)
    de=df=None
    reason,df,de=forces_guard(physical_final,(reference_ml,))
    evalok=reason is None and geometry_gate(initial,current,control) is None
    common=set()
    for _,s in keeper+[(0,initial)]:
        common.update(s["shell"])
    dt=time.perf_counter()-start_clock
    accepted=sum(row["accepted"] for row in trace)
    q=dict(**plain(current),**physical_final,recovered_target_n=len(current["hits"]),false_n=len(current["false"]),
        accepted=accepted,rejected=sum(row["status"].startswith("REJECT") for row in trace),native_calls=native,
        proposed_rounds=len(trace),actual_goal_calls=sum(row["evals"] for row in trace),
        actual_geom_iterations=sum(row["iter_budget"] for row in trace),
        accepted_reconstructions=newly_found,passed_native_recon=first,final_quality_pass=evalok,
        maxF_delta_initial=df,energy_delta_initial=de,wall_s=dt,budget_fit_proposals_converged=sum(
            row["stationary"] for row in trace),status="OK",lattice_relative_diff=0.,
        termination=("COMPLETE_GRAPH" if current["relation"]=="EQUIVALENT" else
        "NO_ACCEPTED_UPDATE_WITHIN_BUDGET" if not accepted else "BUDGET_EXHAUSTED"),
        n_mlip_candidate_calls=sum(row["mlip_gate_called"] for row in trace))
    return q,endpoint.as_dict(),trace,common


def job(ref):
    cid,start=ref
    identity=dict(id=cid,start=start,subset="control" if start=="original" else "generated")
    t=time.perf_counter()
    try:
        source=setup(cid,start)
        ref_mlip=physical(source[0])
        baseline=dict(**identity,structure=source[0].as_dict(),physical=ref_mlip,
                      sha_role="ARCHIVE_REUSE_COORDS",prep_wall_s=time.perf_counter()-t)
    except Exception as exc:
        return None,[(dict(**identity,arm=arm,status="ERROR",error=repr(exc),traceback=traceback.format_exc()),
                      None,[],set()) for arm in ARMS]
    result=[]
    for arm in ARMS:
        label=dict(**identity,arm=arm)
        try:
            q,s,trace,common=arm_run(source,arm,ref_mlip)
            result.append((dict(**label,**q),s,[dict(**label,**row) for row in trace],common))
        except Exception as exc:
            result.append((dict(**label,status="ERROR",error=repr(exc),traceback=traceback.format_exc()),None,[],set()))
    return baseline,result


def main():
    warnings.filterwarnings("ignore")
    assert read(OUT/"A_summary.json")["primary"]=="C4"
    legacy_calibration()
    ids,focus,_,controls=cohort()
    cases=[(cid,"R3") for cid in focus]+[(cid,"original") for cid in controls]+[(cid,"S0") for cid in focus]
    folder=OUT/"update_geometries"
    folder.mkdir()
    rows=[]
    trace=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k,(base,result) in enumerate(pool.map(job,cases,chunksize=1)):
            common={e for q,s,tr,keys in result for e in keys}
            if base:
                basefile=folder/(base["id"]+"_"+base["start"]+"_initial.json")
                save(basefile,base)
            for q,s,tr,keys in result:
                if s is not None:
                    dest=folder/(q["id"]+"_"+q["start"]+"_"+q["arm"]+".json")
                    save(dest,s)
                    cif=dest.with_suffix(".cif")
                    Structure.from_dict(s).to(filename=str(cif))
                    q.update(shared_nonedge_universe=len(common),nonedge_rate=(
                        q["false_n"]/len(common) if common else 0.),endpoint=str(dest.relative_to(OUT)),
                        endpoint_sha=sha(dest),cif=str(cif.relative_to(OUT)),cif_sha=sha(cif),
                        preflight_seconds=base["prep_wall_s"])
                rows.append(q)
                trace.extend(tr)
            if k%5==4:
                print("finished inputs",k+1,flush=True)
    save(OUT/"B_updates.json",rows)
    store(OUT/"threshold_update_trace.csv",trace or [{"status":"NO_VALID_TRIAL"}])
    print("Finished",len(rows),Counter(q["status"] for q in rows),flush=True)


if __name__=="__main__":
    main()
