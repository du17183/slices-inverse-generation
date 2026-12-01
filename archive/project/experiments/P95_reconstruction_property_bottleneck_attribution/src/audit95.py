"""Link P94 to original tracks and certify periodic quotient connectivity."""
import csv
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import warnings

from common95 import *

SHAPES=re.compile(r"shapes \((\d+),(\d+)\) and \((\d+),(\d+)\) not aligned")


def load_bytes(f,expect):
    raw=f.read_bytes()
    actual=sha256(raw).hexdigest()
    assert actual==expect,(f,actual,expect)
    return json.loads(raw)


def audit_cell(c):
    ed,s,case=c["edition"],c["seed"],c["case"]
    z=P[ed]/"runs"/str(s)
    base=z/"test"
    casecfg=c["config"]
    source=str(casecfg["path"])
    assert P94INDEX[source]["sha256"]==casecfg["sha256"]
    roster=load_bytes(z/"manifests/test_requests.json",P94INDEX[str(z/"manifests/test_requests.json")]["sha256"])
    a=base/"analysis"/f"rows_{case}.json"
    original=load_bytes(a,P94INDEX[str(a)]["sha256"])
    generation={}
    for part in sorted((base/"generation"/case).glob("block_*.json")):
        pack=load_bytes(part,P94INDEX[str(part)]["sha256"])
        assert pack["weight_sha"]==casecfg["sha256"]
        for v in pack["records"]:
            assert v["request_id"] not in generation
            generation[v["request_id"]]=v,str(part)
    assert len(c["rows"])==len(roster)==len(original)==len(generation)
    out=[]
    for r,match,req in zip(c["rows"],original,roster,strict=True):
        g,block=generation[r["request"]]
        raw=Path(r["raw_receipt"])
        score=Path(r["prediction_receipt"])
        worker=load_bytes(raw,P94INDEX[str(raw)]["sha256"])
        align=load_bytes(score,P94INDEX[str(score)]["sha256"])
        assert r["id"]==g["sample_id"]==match["id"]==align["sample_id"]==worker["sample_id"]
        assert r["request"]==g["request_id"]==match["request"]==worker["request_id"]==req["request_id"]
        assert r["rng"]==req["rng"]==g["rng_seed"]==worker["rng_seed"]
        assert r["raw"]==g["slices"]==worker["slices"] and g["token_ids"]==worker["token_ids"]
        assert r["case"]==g["case"]==worker["case"] and g["weight_sha"]==worker["weight_sha"]==casecfg["sha256"]
        assert r["status"]==match["status"]==worker["status"]==P94CSV[r["id"]]["status"]
        assert r["P0"]==match["P0"]==worker.get("eform_proxy")
        assert r["ALIGNN"]==match["ALIGNN"]==align["prediction"]
        assert r["ref"]==match["ref"] and r["assoc"]==match["assoc"] and r["formula"]==match["formula"]
        assert bool(r.get("unique"))==(P94CSV[r["id"]]["unique"]=="True")
        assert bool(r.get("novel"))==(P94CSV[r["id"]]["novel"]=="True")
        for p in ("ALIGNN","P0"):
            assert bool(r.get(p+"_joint"))==(P94CSV[r["id"]][p+"_joint"]=="True")
        assert g["cohort_seed"]==s
        wlog=Path(worker["evidence_dir"])/"worker_logs"/f'{r["index"]:04d}.log'
        trace=worker.get("traceback")
        if trace or worker["status"]=="NO_REFINED_ENDPOINT":
            if wlog.is_file():
                log_sha=digest(wlog)
                parent=SEALS[ed][str(wlog.relative_to(P[ed]))]
                assert parent==log_sha,wlog
                log=wlog.read_text(errors="replace")
            else:
                log_sha=log=None
        else:
            log_sha=log=None
        for key in ("cif","structure"):
            if r[key]:
                assert Path(r[key]).is_file() and r[key] in P94INDEX
        out.append(dict(r,model_train_seed=g["train_seed"],generation_block=block,
            reconstruction_rng_seed=req["rng"]+r["index"],traceback=trace,worker_log=str(wlog) if log is not None else None,
            worker_log_sha=log_sha,error_log_tail=log[-3500:] if log else None,relax_converged=worker.get("relax_converged"),
            stages_returned=worker.get("stages"),history_archive=str(a),
            volume_per_atom=worker.get("volume_per_atom_A3"),collisions=worker.get("collision"),
            min_distance=worker.get("minimum_periodic_distance_A"),cell_condition=worker.get("lattice_condition"),
            model_path=source,alignn_weights=align["weights_sha"],cif_sha=P94INDEX[r["cif"]]["sha256"] if r["cif"] else None))
    for proxy in ("ALIGNN","P0"):
        for name,f in (("reasonable","reasonable"),("unique","unique"),("novel","novel"),("joint",proxy+"_joint")):
            assert abs(100*sum(bool(x.get(f)) for x in out)/len(out)-c["metrics"][proxy][name])<1e-12
    return out


def graph_parser():
    import numpy as np
    from slices.core import SLICES
    global parser
    parser=SLICES(relax_model="none")
    warnings.filterwarnings("ignore",module="pymatgen")


def graph_stats(text):
    from collections import deque
    from sympy import Matrix,ZZ
    from sympy.matrices.normalforms import smith_normal_form
    import numpy as np
    parser.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    el=list(parser.atom_symbols)
    n=len(el)
    es=np.concatenate((parser.edge_indices,parser.to_jimages),axis=1).astype(int).tolist()
    graph=defaultdict(list)
    for u,v,*t in es:
        graph[u].append((v,t))
        graph[v].append((u,[-z for z in t]))
    positions={}
    comps=[]
    vectors=[]
    for root in range(n):
        if root in positions:
            continue
        q=deque([root])
        positions[root]=np.zeros(3,dtype=int)
        part=[]
        while q:
            u=q.popleft()
            part.append(u)
            for v,t in graph[u]:
                if v not in positions:
                    positions[v]=positions[u]+t
                    q.append(v)
        subset=set(part)
        edge=[(a,b,t) for a,b,*t in es if a in subset]
        w=[tuple(int(q) for q in positions[a]+t-positions[b]) for a,b,t in edge]
        w=[q for q in w if any(q)]
        vectors.extend(w)
        smith=smith_normal_form(Matrix(w).T,domain=ZZ) if w else None
        dg=[abs(int(smith[i,i])) for i in range(min(smith.shape)) if smith[i,i]] if smith is not None else []
        import math
        comps.append(dict(node_ids=sorted(part),n=len(part),m=len(edge),axis_count=sum(any(t[j]!=0 for _,_,t in edge) for j in range(3)),
                          voltage_rank=len(dg),smith_invariants=dg,lift_components=math.prod(dg) if len(dg)==3 else "COUNTABLY_INFINITE"))
    ncomp=len(comps)
    import math
    pm=smith_normal_form(Matrix(vectors).T,domain=ZZ) if vectors else None
    rank=sum(bool(pm[i,i]) for i in range(min(pm.shape))) if pm is not None else 0
    counts=Counter((min(u,v),max(u,v)) for u,v,*_ in es)
    m=len(es)
    return dict(nodes_exact=n,edges_exact=m,quotient_components=ncomp,components=comps,periodic_lift_components=(
                "COUNTABLY_INFINITE" if any(c["lift_components"]=="COUNTABLY_INFINITE" for c in comps) else sum(c["lift_components"] for c in comps)),
                component_relative_translation_dim=3*(ncomp-1),pooled_voltage_rank=rank,
                axis_count=sum(any(t[j]!=0 for _,_,*t in es) for j in range(3)),self_loops=sum(u==v for u,v,*_ in es),
                zero_voltage_self_loops=sum(u==v and not any(t) for u,v,*t in es),parallel_edges=sum(c-1 for c in counts.values()),
                native_expected_shapes=[[m,m],[m+ncomp-1,3]],parser_hash=ident(dict(elements=el,edges=es,spacegroup=parser.space_group_num)))


def graph_row(r):
    g={}
    if r["normal_readout"] and r["parse"]:
        try: g=graph_stats(r["raw"])
        except (ValueError,KeyError,TypeError,IndexError) as ex:
            g={"graph_diagnostic_error":repr(ex)}
    reason=None
    error=(r.get("reconstruct_error") or "")
    shape=SHAPES.search(error)
    if shape:
        m,cols,rhs,rhs_cols=map(int,shape.groups())
        actual=[[m,cols],[rhs,rhs_cols]]
        reason="P74_ARC_RHS_MISMATCH" if (actual==g.get("native_expected_shapes") and
                 g["quotient_components"]>1 and "line 969, in lattice_arcs" in (r["traceback"] or "")) else "OTHER_MATRIX_SHAPE"
        g["traceback_shapes"]=actual
    elif r["status"]=="WATCHDOG_TIMEOUT": reason="WATCHDOG_UNOBSERVED_STAGE"
    elif r["status"]=="NATIVE_GRAPH_REJECTED": reason="NATIVE_CHECK_REJECTED"
    elif r["status"]=="SYNTAX_FAIL": reason="MISSING_EOS" if not r["has_eos"] else "SYNTAX"
    elif r["status"]=="PARSER_FAIL": reason="PARSER"
    elif r["status"]=="NO_REFINED_ENDPOINT":
        log=(r.get("error_log_tail") or "").lower()
        reason="OPTIMIZATION_CELL_COLLAPSE" if "collapse" in log else "MISSING_REFINED_ENDPOINT"
    elif r["status"]=="RECONSTRUCTION_FAIL":
        tr=r["traceback"] or ""
        if "math domain error" in error and ("sqrt" in tr or "get_inner_p_target" in tr):
            reason="GFNFF_SQRT_DOMAIN" if "get_inner_p_target" in tr else "OTHER_SQRT_DOMAIN"
        elif "LinAlgError" in error: reason="LINEAR_ALGEBRA"
        elif "NoneType" in error and "sqrt" in tr:
            reason="GFNFF_MISSING_TARGET" if "get_inner_p_target" in tr else "SQRT_NONNUMERIC"
        else: reason="OTHER_RUNTIME_EXCEPTION"
    elif r["full"] and not r["reasonable"]: reason="GEOMETRY_REJECTED"
    elif r["full"]:reason="FINAL_CIF"
    else:reason="UNKNOWN"
    g["failure_attribution"]=reason
    g["topology_state"]=("UNDERDETERMINED_RELATIVE_TRANSLATION" if g.get("quotient_components",0)>1 else
                         "FINITE_QUOTIENT_CONNECTED" if g.get("quotient_components")==1 else "NOT AVAILABLE")
    return r["id"],g


def main():
    cpu()
    seal=archive(94)
    assert digest(P[94]/"SHA256SUMS")=="ecd2546f89c496cf5919279463572aa42fa3a07bfc0d1cdd0869884edc3e9f1b"
    for p in ("manifests/endpoint_audit.json","manifests/input_sha256.csv","reports/P94_recomputed_per_request_results.csv",
              "manifests/pointer_summary.json","manifests/aggregation.json"):
        assert seal[p]==digest(P[94]/p)
    global P94INDEX,P94CSV,SEALS
    P94INDEX={r["path"]:r for r in rows(P[94]/"manifests/input_sha256.csv")}
    P94CSV={r["id"]:r for r in rows(P[94]/"reports/P94_recomputed_per_request_results.csv")}
    SEALS={e:archive(e) for e in (92,93)}
    cs=read(P[94]/"manifests/endpoint_audit.json")
    with ThreadPoolExecutor(max_workers=10) as pool:
        cells=list(pool.map(audit_cell,cs))
    rr=[r for c in cells for r in c]
    assert len(rr)==len(P94CSV)==8100 and len({r["id"] for r in rr})==8100
    print("IDENTITY VERIFIED",Counter(r["edition"] for r in rr),flush=True)
    with ProcessPoolExecutor(max_workers=6,initializer=graph_parser) as pool:
        gs=dict(pool.map(graph_row,rr,chunksize=25))
    for r in rr:r.update(gs[r["id"]])
    emit(HOME/"reports/P95_unified_request_index.csv",rr)
    errors=[r for r in rr if r["failure_attribution"]!="FINAL_CIF"]
    emit(HOME/"reports/P95_reconstruction_error_catalog.csv",errors)
    dump(HOME/"manifests/history_rows.json",rr)
    # Reuse source-file identities verified in P94 and explicitly add newly read log and code hashes.
    reads={}
    for r in rr:
        for field in ("raw_receipt","prediction_receipt","generation_block","structure","cif","history_archive"):
            p=r.get(field)
            if p: reads[p]=dict(path=p,sha256=P94INDEX[p]["sha256"],role=field,verification="boundary_read_or_P94_structure_seal")
        if r["worker_log"]:
            p=r["worker_log"]
            reads[p]=dict(path=p,sha256=r["worker_log_sha"],role="worker_log",verification="parent_seal_read")
    for file in sorted((P[94]/"reports").glob("*.md")):
        assert digest(file)==seal[str(file.relative_to(P[94]))]
        reads[str(file)]=dict(path=str(file),sha256=digest(file),role="P94_report",verification="P94_seal")
    files=[
     P[73]/"reports/P73_final_decision.md",P[73]/"reports/P73_per_request_failure_attribution.csv",P[73]/"reports/P73_cpu_verifier_results.md",
     P[74]/"reports/P74_final_decision.md",P[74]/"connectivity/disconnected_145.csv",P[74]/"src/matrix74.py",
     P[75]/"reports/P75_final_decision.md",P[75]/"src/component_reconstructor.py",P[75]/"gfnff_patch/guarded_targets.py",
     P[75]/"gfnff_patch/summary.json",P[82]/"reports/P82_multitarget_condition_control.md",P[82]/"reports/P82_condition_intervention_results.md",
     P["76R"]/"reports/P76R_evaluator_validation.md",P["76R"]/"manifests/P76R_formation_energy_labels.csv",
     P[94]/"SHA256SUMS",P[94]/"manifests/endpoint_audit.json",P[94]/"manifests/pointer_summary.json",
     P[93]/"manifests/git_identity.json",P[92]/"manifests/git_identity.json",
     ROOT/"scripts/evaluate.py",ROOT/"configs/development.json",*(CORE/x for x in ("core.py","tobascco_net.py","relax_backends.py"))
    ]
    for p in files:
        if p.is_file():
            reads[str(p)]=dict(path=str(p),sha256=digest(p),role="historical_context_or_backend",verification="content_read")
        else:
            reads[str(p)]=dict(path=str(p),sha256=None,role="historical_context_or_backend",verification="NOT AVAILABLE")
    emit(HOME/"reports/P95_evidence_provenance.csv",sorted(reads.values(),key=lambda q:q["path"]))
    print("GRAPH COMPLETE",len(gs),"ERRORS",len(errors),flush=True)
    for a in ARMS:
        subset=[r for r in rr if r["edition"]==93 and r["arm"]==a]
        print(a,Counter(r["failure_attribution"] for r in subset),Counter(r.get("quotient_components") for r in subset if r["native"]),flush=True)


if __name__=="__main__":main()
