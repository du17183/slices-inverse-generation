"""Independent read-back of frozen proofs and paired geometry results."""
from collections import Counter,defaultdict
import csv
from itertools import chain
from functools import lru_cache
from statistics import median
import json
import warnings

import numpy as np
from pymatgen.core import Structure

from p21_common import direct_graph,graph_from_edges,gkeys
from p22_data import arm_data,calibration,cohort
from periodic_relation import check_witness,relation
from certify import validate,witness
from p24_common import OUT,P20,manifest,read,rows,save,sha,store,verified,jdump
import calibrate_certificates as cal
from route import rebuild_model

ARMS=("G0","G1","G2","G3","G4")
PHASES=("focus","positive","stratified")
PANELS=("focus","positive","found","conflict","unknown")


def flatten(q):
    return {k:jdump(v) if isinstance(v,(list,tuple,dict)) else v for k,v in q.items()}


def write_empty(path,fields):
    with path.open("x",newline="") as f:
        csv.writer(f).writerow(fields)


def verify_A():
    data=rows(OUT/"tiered_certificate_metrics.csv")
    trace=rows(OUT/"certificate_stage_trace.csv")
    assert len(data)==168*5*4
    table=defaultdict(set)
    for q in data:
        assert q["status"]==q["expected"]
        table[q["panel"],q["id"]].add(q["status"])
    assert len(table)==168 and all(len(q)==1 for q in table.values())
    pack_count=Counter()
    folder=OUT/"certificate_witnesses"
    for p in sorted(folder.glob("*.json")):
        q=read(p)
        assert q["interval_sha"]==sha(OUT/"C4_identity/calibrated_intervals.csv")
        edges=[(i,j,tuple(n),a,b) for i,j,n,a,b in q["proof_edges"]]
        proofs=q["proofs_checked"]
        s=Structure.from_dict(q["anchor"])
        for arm,w in proofs.items():
            if w["proof"] is not None:
                c=w["proof"]
                i,j,n=c["pair"]
                c["pair"]=(i,j,tuple(n))
                if c.get("path"):
                    c["path"]=[(k,u,v,tuple(n)) for k,u,v,n in c["path"]]
                validate(c,s,edges,q["ratio"])
                pack_count["verified_proof"]+=1
            if w["found"]:
                a=w["found"]
                ref=graph_from_edges(a["species"],a["source_graph"])
                pred=graph_from_edges(a["species"],a["extracted_graph"])
                ws=a["paired_certificate"]
                assert check_witness(ref,pred,ws["mapping"],ws["basis"],ws["gauge"])
                pack_count["verified_witness"]+=1
        if proofs["C0"]["found"]:
            s0=Structure.from_dict(proofs["C0"]["found"]["structure"])
            if not p.with_suffix(".cif").exists():
                s0.to(filename=str(p.with_suffix(".cif")))
            after=direct_graph(Structure.from_file(p.with_suffix(".cif")))
            a=proofs["C0"]["found"]
            ref=graph_from_edges(a["species"],a["source_graph"])
            assert relation(ref,after)[0]=="EQUIVALENT"
            pack_count["CIF_readback"]+=1
    assert pack_count=={"verified_proof":176,"verified_witness":276,"CIF_readback":69}
    a=read(OUT/"A_summary.json")
    assert a["exact_agreement"]
    time_summary={}
    for arm,msg in a["repeat_totals"].items():
        v={kind:[q[kind] for q in msg] for kind in ("cert_s","solver_s","total_s","uniform_s")}
        rate={"certificate_vs_C0":[1-m["cert_s"]/n["cert_s"] for m,n in zip(msg,a["repeat_totals"]["C0"],strict=True)],
              "workflow_vs_C0":[1-m["total_s"]/n["total_s"] for m,n in zip(msg,a["repeat_totals"]["C0"],strict=True)],
              "workflow_vs_uniform":[1-m["total_s"]/m["uniform_s"] for m in msg]}
        time_summary[arm]=dict(**{k:dict(median=median(t),min=min(t),max=max(t)) for k,t in v.items()},
             relative_gains={k:dict(median=median(t),min=min(t),max=max(t)) for k,t in rate.items()})
    summary_path=OUT/"A_timing_summary.json"
    if summary_path.exists():
        assert read(summary_path)==time_summary
    else:
        save(summary_path,time_summary)
    return dict(n_entries=len(data),n_traces=len(trace),verified=pack_count)


def comparator(cases,by,base,trial):
    # Resample source graph clusters, not individual proposals or periodic edges.
    group=defaultdict(list)
    gains,losses=[],[]
    for cid in cases:
        a,b=by[cid,base],by[cid,trial]
        cl=manifest()[a["id"]+"-S0"]["cluster"]
        gain=int(b["full"])-int(a["full"])
        group[cl].append(gain)
        if gain==1:
            gains.append(cid)
        elif gain==-1:
            losses.append(cid)
    counts=np.array([(sum(v),len(v)) for v in group.values()])
    rng=np.random.default_rng(240701)
    dist=[]
    for _ in range(10):
        boot=counts[rng.integers(len(counts),size=(1000,len(counts)))].sum(axis=1)
        dist.extend(boot[:,0]/boot[:,1])
    return dict(n=len(cases),clusters=len(group),delta=float(counts[:,0].sum()/counts[:,1].sum()),
                bootstrap95=np.quantile(dist,(.025,.975)).tolist(),gains=gains,losses=losses)


def reportB():
    files=[read(OUT/(p+"_arms.json")) for p in PHASES]
    q=list(chain.from_iterable(files))
    trace=list(chain.from_iterable(read(OUT/(p+"_trace.json")) for p in PHASES))
    assert len(q)==470 and len(trace)==7520
    keys={(x["case"],x["arm"]):x for x in q}
    assert len(keys)==len(q)==94*5
    meta=read(OUT/"B_cohorts.json")
    assert len(meta["degenerate"])==14
    store(OUT/"technical_unevaluable.csv",[dict(id=i,start=start,status=status) for i,start,status in meta["degenerate"]])
    check=Counter()
    for fact in q:
        assert fact["status"]=="OK" and fact["native_calls"]==16
        s=Structure.from_dict(read(OUT/fact["endfile"]))
        assert sha(OUT/fact["endfile"])==fact["end_sha"] and sha(OUT/fact["cif"])==fact["cif_sha"]
        assert fact["volume_relative_change"]==0.
        initial=Structure.from_dict(read(OUT/fact["source_file"])["base_structure"])
        assert np.array_equal(initial.lattice.matrix,s.lattice.matrix)
        assert fact["mlip_calls"]<=2
        if fact["arm"]=="G4" and fact["accepted"]:
            assert fact["lost_source_final"]==0 and fact["new_false_final"]==0 and fact["quality_guard_pass"]
        if fact["arm"]=="G4" and fact["full"]:
            raw=read(OUT/fact["source_file"])
            r=graph_from_edges([z.specie.symbol for z in s],raw["graph_source"])
            observed=direct_graph(Structure.from_file(OUT/fact["cif"]))
            assert relation(r,observed)[0]=="EQUIVALENT"
            check["G4_full_CIF_readback"]+=1
        for key in ("recall","precision","F1","nonedge_rate"):
            fact[key+"_delta"]=fact[key]-fact[key+"_before"]
        fact["min_distance_A_delta"]=fact["min_distance_A"]-fact["min_distance_before"]
    if any(x["decision"]=="NUMERIC_OR_GRAPH_FAILURE" for x in trace):
        check["NUMERIC_OR_GRAPH_FAILURE"]=sum(x["decision"]=="NUMERIC_OR_GRAPH_FAILURE" for x in trace)
    for x in trace:
        if x["accepted"] and x["arm"]=="G4":
            assert x["lost_existing_source"]==0 and x["false_add"]==0 and x["physical_attempt"]
        if x["arm"] in ("G3","G4") and x["move_atoms"]:
            assert len(x["move_atoms"])<=3 and x["step_A"] in (.005,.010,.020,.050)
    store(OUT/"local_proposal_trace.csv",[flatten(x) for x in trace])
    accepted=[flatten(x) for x in trace if x["accepted"]]
    rejected=[flatten(x) for x in trace if not x["accepted"]]
    if accepted:
        store(OUT/"accepted_updates.csv",accepted)
    else:
        write_empty(OUT/"accepted_updates.csv",list(trace[0]))
    store(OUT/"rejected_updates.csv",rejected)
    store(OUT/"final_graph_recovery.csv",[flatten(u) for u in q])
    for label,f in (("missing_edges","missing"),("competing_neighbors","competitors")):
        a=[x for p in PHASES if (OUT/(p+"_"+f+".csv")).exists() for x in rows(OUT/(p+"_"+f+".csv"))]
        store(OUT/(label+".csv"),a)
    summaries={}
    effects={}
    for p in PANELS:
        summaries[p]={}
        cases=sorted({x["case"] for x in q if x["panel"]==p})
        effects[p]={a:comparator(cases,keys,a,"G4") for a in ARMS if a!="G4"}
        for arm in ARMS:
            subset=[keys[c,arm] for c in cases]
            da=[x for x in trace if x["panel"]==p and x["arm"]==arm]
            summaries[p][arm]=dict(n=len(cases),full_before=sum(x["initial_full"] for x in subset),
               full=sum(x["full"] for x in subset),gain=sum(x["full"] and not x["initial_full"] for x in subset),
               quality=sum(x["quality_guard_pass"] for x in subset),accepts=sum(x["accepted"] for x in subset),
               lost_source=sum(x["lost_source_final"] for x in subset),
               new_false=sum(x["new_false_final"] for x in subset),native_calls=sum(x["native_calls"] for x in subset),
               goal_calls=sum(x["goal_calls"] for x in subset),mlip_calls=sum(x["mlip_calls"] for x in subset),
               wall=float(sum(x["wall_s"] for x in subset)),raw_edge_gain_attempts=sum(
                   (x.get("raw_target_gain") or 0)>0 for x in da),
               mode_raw_edge_gains=Counter(x["mode"] for x in da if (x.get("raw_target_gain") or 0)>0),
               reasons=Counter(x["decision"] for x in da),
               **{k:float(np.mean([x[k] for x in subset])) for k in ("recall","recall_delta","precision","F1",
                                          "nonedge_rate","nonedge_rate_delta","min_distance_A")})
    b={"panels":summaries,"effects":effects,"n_endpoints":len(q),"n_trace":len(trace),"n_shared_initial_native":94,
       "n_native_extractions":94+len(trace),"verified":check}
    rebuild_model()
    calibration()
    for u in q:
        if u["panel"]!="conflict" or not u["full"]:
            continue
        cid=u["id"]
        s0,_,g,es,_,_,_=arm_data(cid)
        endpoint=Structure.from_dict(read(OUT/u["endfile"]))
        bands,ratio=cal.get_bands("C4",g,es)
        assert witness(endpoint,s0,g,es,bands,ratio,manifest()[cid+"-S0"]["target_system"]) is None
    # The historical SLI2Cry ends remain a separate archival reference.
    old=rows(verified(P20,"results/p20/periodic_edge_mapping.csv"))
    ledger=[x for x in {"focus","found","conflict","unknown"}]
    early={r["candidate_id"]:r for r in old if r["stage"]=="S1" and r["comparison"] in ("SOURCE_TO_FIXED_STAGE","ALL")}
    store(OUT/"historical_SLI2Cry_reference.csv",[
        dict(id=x["id"],panel=x["panel"],historical_phase="P20_S1",input_compatible=x["start"]=="S0",
             archive_relation=early[x["id"]]["graph_relation"],score=early[x["id"]]["recall"],
             compare_scope="HISTORICAL_VARIABLE_CELL_NATIVE_NOT_MATCHED") for x in q
        if x["arm"]=="G0" and x["panel"] in ledger])
    s=summaries
    fg=s["focus"]["G4"]
    passed=(len(effects["focus"]["G2"]["gains"])>len(effects["focus"]["G2"]["losses"]) and fg["gain"]>0
            and fg["nonedge_rate_delta"]<=0 and fg["quality"]==fg["n"]
            and s["positive"]["G4"]["full"]==20)
    b["B_pass"]=passed
    save(OUT/"B_summary.json",b)
    a=read(OUT/"A_summary.json")
    ok_a=a["pass_A_certificate"] and a["pass_A_vs_uniform"]
    save(OUT/"joint_gate.json",dict(A_pass=ok_a,B_pass=passed,executed=False,
          verdict="ELIGIBLE_BUT_UNRUN" if ok_a and passed else "BLOCKED_BY_FAILED_INDEPENDENT_GATE"))
    return dict(n=len(q),n_trace=len(trace),verified=check,B_pass=passed)


def main():
    warnings.filterwarnings("ignore")
    a=verify_A()
    b=reportB()
    save(OUT/"delivery_verification.json",dict(A=a,B=b))
    print(jdump(dict(A=a,B=b)))


if __name__=="__main__":
    import sys
    if "--A-only" in sys.argv:
        warnings.filterwarnings("ignore")
        print(jdump(verify_A()))
    else:
        main()
