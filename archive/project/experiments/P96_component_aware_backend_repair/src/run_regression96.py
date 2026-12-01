"""CPU regression using sealed historical inputs, P75 fixtures and old targets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr,redirect_stdout
import gzip
import io
import os
from pathlib import Path
from time import monotonic,process_time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from slices.core import SLICES
from slices.gfnff_helper import LEGACY86_PARAM_FILE,run_gfnff_helper

from evidence96 import D, HIST, M, P, R, cpu, digest, dump, emit, hash_text, ident, load_verified, read, rows, usage
from geometry_constraints import Constraints
from graph53 import parse
from matrix_solver import validated_edges
from numerical_guards import TargetDomainError,assemble,guarded_assembly,records,sqrt_norm2
from reconstruction_backend import ReconstructionBackend
from replay95 import copies
from synthetic74 import fixtures


def init():
    cpu()
    global engine
    runtime=D/"geometry_workers"/str(os.getpid())
    runtime.mkdir(parents=True,exist_ok=True)
    engine=ReconstructionBackend(runtime)


def request(task):
    r,rep,group=task
    folder=D/group/ident(r["id"])[:20]/f"repeat_{rep}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").is_file():
        raise RuntimeError(f"Existing sealed receipt {folder}")
    start,c=monotonic(),process_time()
    captured=io.StringIO()
    with redirect_stdout(captured),redirect_stderr(captured):
        out=engine.reconstruct(r["raw"],seed=r["reconstruction_rng_seed"],index=r["index"],folder=folder,
                   required_eos=bool(r["normal_readout"]),certificate=r.get("parser_hash"))
    raw_sha=digest(r["cif"]) if r.get("cif") else None
    if raw_sha:
        assert raw_sha==r["cif_sha"]
    sha_equal=out["cif_sha256"]==raw_sha if raw_sha else None
    match=None
    got=out["cif"] or out["diagnostics"].get("diagnostic_cif")
    if raw_sha and got:
        if sha_equal:
            match=True
        else:
            a,b=(Structure.from_file(k,primitive=False) for k in (r["cif"],got))
            matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
            match=bool(matcher.fit(a,b) and matcher.fit(b,a))
    out.update(id=r["id"],request_id=r["request"],repeat=rep,set=group,
           old_status=r["status"],old_error=r.get("reconstruct_error"),old_reasonable=r["reasonable"],original_cif=r.get("cif"),
           original_cif_sha=raw_sha,old_cpu_s=r.get("reconstruct_cpu"),old_wall_s=r.get("reconstruct_wall"),
           same_raw_cif=sha_equal,structure_match=match,receipt=str(folder/"receipt.json"),
           index=r["index"],rng=r["reconstruction_rng_seed"],**usage(start,c))
    dump(folder/"receipt.json",out)
    (folder/"process.log").write_text(captured.getvalue())
    print(group,r["id"],rep,out["status"],round(out["wall_s"],2),flush=True)
    return out


def normal_roster(history, gate):
    chosen=[]
    filters=(
        ("single_node",lambda z:z["nodes_exact"]==1),
        ("self_loop_zero",lambda z:z["zero_voltage_self_loops"]>0),
        ("self_loop",lambda z:z["self_loops"]>0),
        ("small_no_loop",lambda z:z["nodes_exact"]<=5 and z["self_loops"]==0),
        ("large",lambda z:z["nodes_exact"]>=18),
        ("many_edges",lambda z:z["edges_exact"]>=55),
        ("multi_edge",lambda z:z["parallel_edges"]>=4),
        ("small_cell",lambda z:z["volume_per_atom"]<=12),
        ("large_cell",lambda z:z["volume_per_atom"]>=35),
        ("three_native_axes",lambda z:z["axis_count"]==3),
        ("no_axis_z_or_other",lambda z:z["axis_count"]<3),
        ("p92_normal",lambda z:z["edition"]==92),
        ("P93_9301",lambda z:z["seed"]==9301),
        ("P93_9302",lambda z:z["seed"]==9302),
        ("P93_9303",lambda z:z["seed"]==9303),
    )
    missing=[]
    candidates=[r for r in history if r["id"] not in gate and r["reasonable"] and r["quotient_components"]==1]
    for tag, fn in filters:
        avail=[r for r in candidates if fn(r) and r["id"] not in {v["id"] for v in chosen}]
        if not avail:
            missing.append(tag)
            continue
        r=min(avail,key=lambda a:ident([tag,a["id"]]))
        chosen.append(r|dict(coverage=tag))
    return chosen,missing


def run_geometry():
    cpu()
    start,c=monotonic(),process_time()
    copies()
    cohort=read(M/"cohorts.json")
    history=read(HIST/"manifests/history_rows.json")
    index={r["id"]:r for r in history}
    gate=cohort["historical"]
    healthy,missing=normal_roster(history,gate)
    emit(M/"P96_normal_roster.csv",(dict(id=r["id"],coverage=r["coverage"],raw_sha=hash_text(r["raw"]),cif_sha=r["cif_sha"]) for r in healthy))
    (M/"normal_roster.sha256").write_text(f'{digest(M/"P96_normal_roster.csv")}  manifests/P96_normal_roster.csv\n')
    tasks=[(index[z],rep,"gate48") for rep in (1,2) for z in gate]
    tasks.extend((z,1,"normal") for z in healthy)
    with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        do=list(pool.map(request,tasks,chunksize=1))
    history_rows=[r for r in do if r["set"]=="gate48"]
    normal=[r for r in do if r["set"]=="normal"]
    successful=[r for r in history_rows if r["original_cif_sha"]]
    failed=[r for r in history_rows if not r["original_cif_sha"]]
    pairs={k:[r for r in history_rows if r["id"]==k] for k in gate}
    repeated=all(len(a)==2 and a[0]["status"]==a[1]["status"] and
                 a[0]["cif_sha256"]==a[1]["cif_sha256"] and
                 a[0]["graph_cert_sha256"]==a[1]["graph_cert_sha256"] for a in pairs.values())
    emit(R/"P96_48_case_regression.csv",history_rows)
    emit(R/"P96_backend_regression.csv",normal)
    dump(M/"geometry_summary.json",dict(counts=len(do),successful=len(successful),failed=len(failed),all_repeated=repeated,
             same_successful=sum(r["same_raw_cif"] is True for r in successful),
             normal_same=sum(r["same_raw_cif"] is True for r in normal),normal_count=len(normal),
             missing_historical_coverage=missing,statuses=Counter(r["status"] for r in do),
             failed_status_by_input=Counter(a[0]["status"] for a in pairs.values() if not a[0]["original_cif_sha"]),
             worker_cpu_s=sum(r["cpu_s"] for r in do),worker_peak_RSS_KiB=max(r["peak_process_RSS_KiB"] for r in do),**usage(start,c)))


def historical_generation():
    with gzip.open(P[73]/"manifests/C0_C2_original_generation.jsonl.gz","rt") as f:
        import json
        return {r["sample_id"]:r for r in map(json.loads,f) if r["arm"]=="C2"}


def run_gfnff():
    start,c=monotonic(),process_time()
    folder=D/"gfnff_targets"
    folder.mkdir(exist_ok=True)
    os.chdir(folder)
    parser=SLICES(relax_model="none")
    archive=read(P[74]/"periodic_graph/disconnected_145.json")
    cases=[r for r in archive if r["historical_group"]=="UPSTREAM_OTHER"]
    checked=[]
    for row in cases:
        case_started,c0=monotonic(),process_time()
        header=row["request_id"]
        path=P[75]/"gfnff_patch"/(header+".npz")
        parser.from_SLICES(row["original_slices"],strategy=4,fix_duplicate_edge=True)
        nbf,bonds_live=parser.get_nbf_blist()
        current=run_gfnff_helper(nbf)
        with np.load(path,allow_pickle=False) as file:
            bonds=file["original_bonds"]
            data={k:file["source_"+k] for k in ("blist","vbond","alist","vangl")}
            np.testing.assert_array_equal(bonds,bonds_live)
            assert all(np.array_equal(np.asarray(current[k]),v,equal_nan=True) for k,v in data.items())
        radial,angular=records(data,bonds)
        old,guard, witness={}, {}, []
        for dtype in (np.float32,np.float64):
            before=assemble(radial,angular,guard=False,dtype=dtype)
            after=guarded_assembly(data,bonds,dtype=dtype)
            assert before["status"]=="OLD_SQRT_DOMAIN" and after["status"]=="INCONSISTENT_CONSTRAINTS"
            assert after["failure"] is None
            old[dtype.__name__]=before["failure"]
            guard[dtype.__name__]=after["status"]
            for col in before["collisions"]:
                if col["projected_value"]<0.:
                    j=col["slot"][0]
                    e=parser.edge_indices[j].tolist()+parser.to_jimages[j].tolist()
                    if e[0]==e[1] and e[2:]==[0,0,0]:
                        witness.append(dict(edge=e,values=col))
            np.savez_compressed(folder/(header+"_"+dtype.__name__+".npz"),
                                old_target=before["matrix"],diagnostic_target=after["matrix"],radial=after["radial"],
                                indices=after["indices"],weights=after["weights"])
        assert witness
        checked.append(dict(id=row["sample_id"],old=old,new=guard,classification="INCONSISTENT_RADIAL_ANGLE_TARGET",
              sqrt_clamped=False,normal_values_match=None,archive=str(path),gf_parameter_sha=digest(LEGACY86_PARAM_FILE),
              witness=witness,**usage(case_started,c0)))
    synthetic=[(f["name"],f["slices"]) for f in fixtures() if f["name"] in ("connected6","connected_one_node")]
    history=historical_generation()
    controls=read(P[74]/"reconstruction/connected_controls.json")[:3]
    normal=synthetic+[(r["control"],history[r["control"]]["slices"]) for r in controls]
    output_verified=read(P[75]/"gfnff_patch/summary.json")["normal"]
    assert [x["id"] for x in output_verified]==[s for s,_ in normal]
    for sid,text in normal:
        case_started,c0=monotonic(),process_time()
        parser.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
        legacy=parser.get_inner_p_target()
        nbf,bonds=parser.get_nbf_blist()
        fixed=guarded_assembly(run_gfnff_helper(nbf),bonds)
        assert fixed["status"]=="SUCCESS"
        identical=[np.array_equal(l,r) for l,r in zip(legacy,(fixed["matrix"],fixed["indices"],fixed["weights"]),strict=True)]
        assert all(identical)
        path=folder/(ident(sid)[:18]+".npz")
        np.savez_compressed(path,before=legacy[0],after=fixed["matrix"],index_before=legacy[1],index_after=fixed["indices"],
                            weight_before=legacy[2],weight_after=fixed["weights"])
        checked.append(dict(id=sid,classification="FINITE_UNCHANGED",matrix_equal=identical[0],indices_equal=identical[1],
                            weights_equal=identical[2],normal_values_match=True,NPZ=str(path),NPZ_sha=digest(path),**usage(case_started,c0)))
    try:
        sqrt_norm2(-1e-15)
        raise AssertionError("No unconditional clamp allowed")
    except TargetDomainError:
        pass
    assert len(cases)==3 and len(normal)==5
    emit(R/"P96_gfnff_regression.csv",checked)
    dump(M/"gfnff_summary.json",dict(historical=3,controls_equal=5,GFN_parameter_asset=str(LEGACY86_PARAM_FILE),
                                      GF_param_sha256=digest(LEGACY86_PARAM_FILE),**usage(start,c)))


def main():
    import sys
    if sys.argv[1:]==["geometry"]:
        run_geometry()
    elif sys.argv[1:]==["gfnff"]:
        run_gfnff()
    else:
        raise SystemExit("Use geometry or gfnff")


if __name__=="__main__":
    main()
