"""Re-evaluate every historical request on the sealed P96 backend."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
from functools import lru_cache
from pathlib import Path
import io
import json
import os
from time import monotonic,process_time

from evidence96 import D,HIST,HERE,M,P,R,cpu,digest,dump,emit,hash_text,ident,read,rows,usage
from reconstruction_backend import ReconstructionBackend
from status_contract import Status


def seal_map():
    shape,geo,gn=(read(M/k) for k in ("matrix_summary.json","geometry_summary.json","gfnff_summary.json"))
    assert shape["reproduced_p93"]==194 and shape["reproduced_p74"]==142
    assert shape["P93"]==199 and shape["statuses"]=={"PARAMETERIZED_FAMILY":344}
    assert shape["max_system_residual"]<1e-9 and shape["max_edge_residual"]<1e-9
    assert geo["same_successful"]==48 and geo["all_repeated"] and geo["normal_same"]==geo["normal_count"]>=10
    assert gn["historical"]==3 and gn["controls_equal"]==5
    test_log=HERE/"logs/test_suite.log"
    assert "\nOK\n" in test_log.read_text()
    lock=M/"engineering_gate_lock.json"
    if lock.is_file():
        assert read(lock)["status"]=="PASS"
        lock=M/"panel_resume_source_lock.json"
    dump(lock,dict(status="PASS",gpu_hours=0,verified_files={str(p):digest(p)
          for p in [test_log,*(M/k for k in ("cohort_inputs.sha256","matrix_summary.json","geometry_summary.json","gfnff_summary.json")),
                    *sorted((HERE/"src").glob("*.py")), *sorted((HERE/"tests").glob("*.py"))]}))
    return {r["path"]:r["sha256"] for r in rows(P[94]/"manifests/input_sha256.csv")}


def init(hashes, recovery):
    global engine, sealed, resumed
    cpu()
    runtime=D/("panel_workers_resume" if recovery else "panel_workers")/str(os.getpid())
    runtime.mkdir(parents=True)
    engine=ReconstructionBackend(runtime)
    sealed=hashes
    resumed=recovery


def verified_read(path):
    file=Path(path)
    b=file.read_bytes()
    from hashlib import sha256
    assert sha256(b).hexdigest()==sealed[path],path
    return json.loads(b)


def cached_endpoint(r, result):
    if not r["full"]:
        return None
    assert len(result["components"])==1 and result["native_pass"] and result["matrix_solved"]
    source=verified_read(r["raw_receipt"])
    assert source["status"]=="FULL_ENDPOINT" and source["full_reconstruction"] and source["stages"]==3
    assert source["slices"]==r["raw"] and source["sample_id"]==r["id"] and source["request_id"]==r["request"]
    assert source["rng_seed"]+source["candidate_id"]==r["reconstruction_rng_seed"]
    source_folder=Path(source["evidence_dir"])
    endpoint=str(source_folder/source["structure_json"])
    assert endpoint==r["structure"] and str(Path(endpoint).with_suffix(".cif"))==r["cif"]
    assert digest(r["cif"])==r["cif_sha"]==sealed[r["cif"]]
    st=verified_read(endpoint)
    assert ident(st)==r["normalized_structure_sha"]
    assert source["reasonable"]==r["reasonable"]
    status=Status.UNIQUE_CIF if r["reasonable"] else Status.GEOMETRY_REJECTED
    return dict(status=status,reason="Authenticated connected-stage memoization, unchanged geometry code",
                cif=r["cif"] if r["reasonable"] else None,cif_sha256=r["cif_sha"],
                diagnostics=dict(geometry_source_sha256=sealed[endpoint],old_worker_receipt_verified=True,
                                 relax_converged=source["relax_converged"],diagnostic_cif=None if r["reasonable"] else r["cif"]))


def evaluate(r):
    start,c=monotonic(),process_time()
    folder=D/"panel_cpu"/ident(r["id"])[:20]
    buff=io.StringIO()
    numerical_replay=bool(r["native"] and r.get("quotient_components")==1 and not r["full"] or
                          r["status"]=="WATCHDOG_TIMEOUT")
    with redirect_stdout(buff),redirect_stderr(buff):
        prior=folder/"receipt.json"
        if numerical_replay and resumed is not None:
            if prior.is_file():
                result=read(prior)
                assert result["input_sha256"]==hash_text(r["raw"]),r["id"]
                assert result["graph_cert_sha256"]==r["parser_hash"],r["id"]
                assert not result["final_energy_evaluated"]
                if result["geometry_endpoint"]:
                    q=result["cif"] or result["diagnostics"].get("diagnostic_cif")
                    assert digest(q)==result["cif_sha256"]
                route="CPU_OPTIMIZATION_REPLAY"
            else:
                assert r["id"]==resumed["case_id"] and r["status"]=="WATCHDOG_TIMEOUT"
                result=ReconstructionBackend().reconstruct(r["raw"],seed=r["reconstruction_rng_seed"],
                       index=r["index"],required_eos=r["normal_readout"],certificate=r.get("parser_hash"))
                result.update(status="TIMEOUT",reason="Owned CPU call did not return within the frozen wall limit; interrupted once",
                              geometry_endpoint=False,cif=None,cif_sha256=None,family=None)
                result["diagnostics"]["external_watchdog"]=resumed
                route="CPU_OPTIMIZATION_REPLAY"
                dump(folder/"external_TIMEOUT_receipt.json",result)
        else:
            result=engine.reconstruct(r["raw"],seed=r["reconstruction_rng_seed"],index=r["index"],
                       required_eos=r["normal_readout"],certificate=r.get("parser_hash"),
                       folder=folder,certified_archive=lambda result:cached_endpoint(r,result))
            route=("VERIFIED_CONNECTED_CACHE" if result["diagnostics"].get("geometry_route") else
                   "COMPONENT_FAMILY_SOLVE" if result["family"] is not None else "CPU_OPTIMIZATION_REPLAY" if numerical_replay else
                   "FROZEN_INTAKE_ONLY")
            if numerical_replay:
                folder.mkdir(parents=True,exist_ok=True)
                dump(prior,result)
                (folder/"process.log").write_text(buff.getvalue())
    if r["raw_native_observed"]:
        assert result["native_pass"]==r["native"],(r["id"],r["native"],result["status"])
    is_endpoint=result["geometry_endpoint"]
    same=bool(r["cif_sha"] and r["cif_sha"]==result["cif_sha256"] and is_endpoint)
    valid=result["status"]=="UNIQUE_CIF"
    reuse="GEOMETRY_SHA_IDENTITY" if same else "NEEDS_NEW_EVALUATION" if is_endpoint else "NO_ENDPOINT"
    proxy, aux = None,None
    if same:
        a=verified_read(r["prediction_receipt"])
        b=verified_read(r["raw_receipt"])
        assert a["sample_id"]==b["sample_id"]==r["id"]
        assert a["prediction"]==r["ALIGNN"] and b.get("eform_proxy")==r["P0"]
        assert a["weights_sha"]==r["alignn_weights"]
        proxy,aux=a["prediction"],b.get("eform_proxy")
    out=dict(id=r["id"],request=r["request"],batch=r["batch"],edition=r["edition"],seed=r["seed"],arm=r["arm"],
         case=r["case"],index=r["index"],input_sha256=result["input_sha256"],graph_sha=result["graph_cert_sha256"],
         mode=route,old_status=r["status"],status=result["status"],reason=result["reason"],native=result["native_pass"],
         matrix_constructed=result["matrix_constructed"],matrix_solved=result["matrix_solved"],family=result["family"] is not None,
         disconnected=len(result.get("components",[]))>1,relative_dof=(result["family"] or {}).get("relative_translation_dof"),
         geometry_endpoint=is_endpoint,old_full=r["full"],reasonable=valid,old_reasonable=r["reasonable"],
         cif=result["cif"] or result["diagnostics"].get("diagnostic_cif"),same_cif_sha=same,
         cif_sha256=result["cif_sha256"],original_cif=r["cif"],original_cif_sha=r["cif_sha"],
         ALIGNN=proxy,P0=aux,proxy_reuse=reuse,target=r["target"],source_prediction_receipt=r["prediction_receipt"],
         source_worker_receipt=r["raw_receipt"],current_receipt=(str(prior if prior.is_file() else folder/"external_TIMEOUT_receipt.json") if numerical_replay else None),
         construct_s=result["diagnostics"].get("construct_s"),solve_s=result["diagnostics"].get("solve_s"),
         phase_seconds=result["diagnostics"].get("phase_seconds"),**usage(start,c))
    return out


def cells(out,data):
    by_group=defaultdict(list)
    original={r["id"]:r for r in data}
    for r in out:
        by_group[(r["edition"],r["seed"],r["arm"],r["case"])].append(r)
    metrics=[]
    for (edition,seed,arm,case),group in sorted(by_group.items()):
        group.sort(key=lambda r:r["index"])
        assert list(range(len(group)))==[r["index"] for r in group]
        o=[original[r["id"]] for r in group]
        unchanged=all(r["reasonable"]==q["reasonable"] and (not r["reasonable"] or r["same_cif_sha"])
                      for r,q in zip(group,o,strict=True))
        if unchanged:
            classes={}
            for r,q in zip(group,o,strict=True):
                r["assoc"]=q["assoc"]
                r["ref_common"]=q["ref"]["common"]
                r["ref_unknown"]=q["ref_unknown"]
                r["e2_group"]=q["e2_group"]
                if not r["reasonable"]:
                    continue
                i=r["index"]
                first=min((j for j in q["assoc"] if j in classes),default=i)
                classes.setdefault(first,[]).append(i)
            source_graph=P[edition]/"runs"/str(seed)/"test"/"analysis"/f"graph_{case}.json"
            graph=read(source_graph)
            for j, members in classes.items():
                r=group[j]
                r.update(unique=True, novel=(not r["ref_common"] and "common" not in r["ref_unknown"]))
                for p in ("ALIGNN","P0"):
                    hit=any(group[k][p] is not None and abs(group[k][p]-group[k]["target"])<=.35 for k in members)
                    r[p+"_joint"]=r["novel"] and hit
            assert all(bool(r.get("unique"))==bool(q.get("unique")) and bool(r.get("novel"))==bool(q.get("novel")) and
                       all(bool(r.get(k+"_joint"))==bool(q.get(k+"_joint")) for k in ("ALIGNN","P0"))
                       for r,q in zip(group,o,strict=True))
            e2=len({r["e2_group"] for r in group if r["reasonable"] and r["e2_group"] is not None})
            assert e2==graph["e2_unique"] and len(classes)==graph["e3_unique"]
        else:
            from rematch96 import rebuild
            graph=rebuild(group, original)
            classes=graph["classes"]
            e2=graph["e2_unique"]
        a=lambda k:sum(bool(r.get(k)) for r in group)
        old=lambda k:sum(bool(r.get(k)) for r in o)
        metrics.append(dict(edition=edition,seed=seed,arm=arm,case=case,requests=len(group),
             graph_pass=a("native"),matrix_success=a("matrix_solved"),families=a("family"),old_cif=old("full"),
             new_geometry_CIF=a("geometry_endpoint"),new_unique_CIF=a("reasonable"),reasonable_unique=a("unique"),
             common_novel_unique=a("novel"),ALIGNN_joint=a("ALIGNN_joint"),P0_joint=a("P0_joint"),
             old_reasonable_unique=old("unique"),old_common_novel_unique=old("novel"),
             old_ALIGNN_joint=old("ALIGNN_joint"),old_P0_joint=old("P0_joint"),E2=e2,E3=len(classes),
             geometry_mean=graph["geometry_mean"],geometry_catalogue_mode="VERIFIED_IDENTICAL_COMPLETE_ENDPOINT_SET" if unchanged else "RECOMPUTED_STRUCTURE_MATCHER",
             changed_or_new=sum(r["proxy_reuse"]=="NEEDS_NEW_EVALUATION" for r in group),optimization_replay=sum(r["mode"]=="CPU_OPTIMIZATION_REPLAY" for r in group)))
    return metrics


def main():
    cpu()
    sealed=seal_map()
    start,c=monotonic(),process_time()
    a=read(HIST/"manifests/history_rows.json")
    assert len(a)==8100
    from replay95 import copies
    copies()
    recovery=read(M/"panel_watchdog_interruption.json") if (M/"panel_watchdog_interruption.json").is_file() else None
    if recovery is not None:
        assert recovery["observed_elapsed_s_lower_bound"]>recovery["frozen_limit_s"]==90
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(sealed,recovery)) as pool:
        new=[]
        for i,result in enumerate(pool.map(evaluate,a,chunksize=2),1):
            new.append(result)
            if i%300==0:
                print(i,Counter(r["mode"] for r in new),flush=True)
    emit(D/"per_request_before_catalogue.csv",new)
    metrics=cells(new,a)
    emit(R/"P96_model_re_evaluation.csv",metrics)
    emit(D/"P96_historical_8100_results.csv",new)
    dump(M/"model_panel_summary.json",dict(samples=len(new),routes=Counter(r["mode"] for r in new),
           statuses=Counter(r["status"] for r in new),proxies=Counter(r["proxy_reuse"] for r in new),
           geometry_replayed=sum(r["mode"]=="CPU_OPTIMIZATION_REPLAY" for r in new), metrics=metrics,
           worker_cpu_s=sum(r["cpu_s"] for r in new),worker_peak_RSS_KiB=max(r["peak_process_RSS_KiB"] for r in new),
           **usage(start,c)))
    print("FINISHED",len(new),len(metrics),flush=True)


if __name__=="__main__":
    main()
