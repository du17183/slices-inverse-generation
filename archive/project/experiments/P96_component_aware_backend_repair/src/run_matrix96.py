"""Reproduce P74/P93 failures and validate repaired affine graph systems."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import io
import os
from time import monotonic,process_time

import numpy as np
from slices.core import SLICES

from evidence96 import D, HIST, M, P, R, cpu, digest, dump, emit, hash_text, ident, read, rows, usage
from graph53 import bag
from matrix_solver import reproduce_legacy,validated_edges
from reconstruction_backend import ReconstructionBackend


def init(mismatch_ids, normalized, frozen):
    global engine, mismatches, old_keys, input_rows
    cpu()
    engine=ReconstructionBackend()
    mismatches=set(mismatch_ids)
    old_keys=normalized
    input_rows=frozen


def examine(row):
    start,c=monotonic(),process_time()
    folder=D/"matrix_receipts"/row["edition"]/(ident(row["id"])[:20])
    folder.mkdir(parents=True,exist_ok=True)
    outlog=io.StringIO()
    with redirect_stderr(outlog),redirect_stdout(outlog):
        parser=engine.parser
        raw,edge=validated_edges(parser,row["text"])
        key=ident([list(raw.elements),edge.tolist()])
        raw_bag=bag(raw.edges)
        assert len(raw.edges)==sum(raw_bag.values())
        capture=folder/"p96_graph.npz"
        result=engine.reconstruct(row["text"],seed=row["seed"],certificate=row.get("cert") or None,matrix_receipt=capture)
        if result["status"]!="PARAMETERIZED_FAMILY":
            raise RuntimeError((row["id"],result["status"]))
        legacy=None
        if row["id"] in mismatches:
            parser.from_SLICES(row["text"],strategy=4,fix_duplicate_edge=True)
            np.random.seed(row["seed"])
            legacy=reproduce_legacy(parser)
            file=folder/"original_arc_operation.npz"
            np.savez_compressed(file,matrix=legacy["matrix"],inverse=legacy["inverse"],rhs=legacy["rhs"])
        with np.load(capture,allow_pickle=False) as a:
            m=len(edge)
            components=len(result["components"])
            assert np.array_equal(edge,a["normalized_edges"]) and np.array_equal(np.asarray(raw.edges),a["raw_edges"])
            assert a["matrix"].shape==(m,m) and a["rhs"].shape==(m,3)
            assert result["diagnostics"]["incidence_rank"]==len(raw.elements)-components
            assert all(item["rank"]==len(item["edge_slots"]) for item in result["diagnostics"]["component_diagnostics"])
            equiv=np.array_equal(edge[:,2:],a["normalized_edges"][:,2:])
        left=tuple(legacy["inverse"].shape) if legacy else None
        right=tuple(legacy["rhs"].shape) if legacy else None
        matched=legacy is not None and left==(m,m) and right==(m+components-1,3) and "not aligned" in (legacy["error"] or "")
        if row.get("shape"):
            assert (list(left),list(right))==tuple(row["shape"]) and matched, row["id"]
        elapsed=usage(start,c)
        result.update(sample_id=row["id"],input_kind=row["edition"],node_count=len(raw.elements),
                      raw_edge_count=len(raw.edges),norm_edge_count=m,axis_count=sum(bool(x) for x in np.any(edge[:,2:]!=0,axis=0)),
                      all_oriented_edges_verified=True,parallel_edges=len(raw.edges)-len({(min(a,b),max(a,b)) for a,b,*_ in raw.edges}),
                      self_loops=sum(a==b for a,b,*_ in raw.edges),all_voltages_verified=equiv,shared_numbering_exact_old_matches=old_keys.get(key,[]),
                      old_left=left,old_rhs=right,old_reproduced=matched,
                      old_exception=legacy["error"] if legacy else None,old_array_file=str(file) if legacy else None,
                      old_array_sha256=digest(file) if legacy else None,final_receipt=str(folder/"receipt.json"),**elapsed)
    (folder/"execution.log").write_text(outlog.getvalue())
    dump(folder/"receipt.json",result)
    return result


def main():
    start,c=monotonic(),process_time()
    cohorts=read(M/"cohorts.json")
    hist={r["id"]:r for r in read(HIST/"manifests/history_rows.json")}
    order=[]
    for id in cohorts["disconnected"]:
        r=hist[id]
        order.append(dict(id=id,edition="P93",text=r["raw"],seed=r["reconstruction_rng_seed"],cert=r["parser_hash"],
                         shape=r["traceback_shapes"] if id in cohorts["matrix"] else None))
    old=read(P[74]/"periodic_graph/disconnected_145.json")
    index=defaultdict(list)
    parser=SLICES(relax_model="none")
    for row in old:
        g,e=validated_edges(parser,row["original_slices"])
        index[ident([list(g.elements),e.tolist()])].append(row["sample_id"])
    p73_failures=rows(P[73]/"reports/P73_per_request_failure_attribution.csv")
    for i,r in enumerate(old):
        order.append(dict(id=r["sample_id"],edition="P74",text=r["original_slices"],seed=7441+i,cert=None,shape=None))
    candidates=cohorts["matrix"]+[r["sample_id"] for r in old if r["historical_group"]=="MATRIX_EXCEPTION"]
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(candidates,dict(index),cohorts)) as pool:
        out=list(pool.map(examine,order,chunksize=2))
    assert len(out)==344 and sum(r["old_reproduced"] for r in out)==336
    new=[r for r in out if r["input_kind"]=="P93"]
    matrix=[r for r in new if r["sample_id"] in cohorts["matrix"]]
    emit(R/"P96_matrix_regression_results.csv", [dict(sample_id=r["sample_id"],old_left=r["old_left"],old_rhs=r["old_rhs"],
           old_reproduced=r["old_reproduced"],status=r["status"],edge_count=r["norm_edge_count"],
           raw_edge_count=r["raw_edge_count"],old_exception=r["old_exception"],axis_count=r["axis_count"],
           old_array_file=r["old_array_file"],old_array_sha256=r["old_array_sha256"],
           set_preserved=r["all_oriented_edges_verified"],period_preserved=r["all_voltages_verified"],
           relative_dof=r["family"]["relative_translation_dof"],**r["diagnostics"]) for r in matrix])
    emit(R/"P96_component_family_results.csv",(dict(sample_id=r["sample_id"],edition=r["input_kind"],status=r["status"],
           graph_cert=r["graph_cert_sha256"],matrix_solved=r["matrix_solved"],components=r["components"],
           periodic_lift=r["periodic_lift"],relative_dof=r["family"]["relative_translation_dof"],
           affine_cartesian_dof=r["family"]["cartesian_free_dof"],cell_identified=bool(r["family"]["known_cell_A"]),
           unique_cif=bool(r["cif"]),edge_residual=r["diagnostics"]["edge_residual"],
           old_reproduced=r["old_reproduced"],old_same_numbered_graph=r["shared_numbering_exact_old_matches"],
           path=r["final_receipt"],wall_s=r["wall_s"],cpu_s=r["cpu_s"],RSS_KiB=r["peak_process_RSS_KiB"]) for r in out))
    by_id={r["sample_id"]:r for r in new}
    # Retain the sealed roster and export the outcome-inclusive crosswalk as the requested filename.
    sealed=M/"frozen_matrix_failure_crosswalk_inputs.csv"
    old_map=rows(M/"P96_matrix_failure_crosswalk.csv")
    if not sealed.exists():
        (M/"P96_matrix_failure_crosswalk.csv").rename(sealed)
    else:
        old_map=rows(sealed)
    emit(M/"P96_matrix_failure_crosswalk.csv",(dict(r, old_operation_reproduced=by_id[r["sample_id"]]["old_reproduced"],
            P74_same_numbered_normalized_graph=by_id[r["sample_id"]]["shared_numbering_exact_old_matches"],
            old_operation_archive=by_id[r["sample_id"]]["old_array_file"],P96_receipt=by_id[r["sample_id"]]["final_receipt"],
            crosswalk_stage="VERIFIED") for r in old_map))
    pack=read(M/"cohorts.json")
    dump(M/"matrix_summary.json",dict(P93=len(new),P74=len(old),reproduced_p93=sum(r["old_reproduced"] for r in new),
        reproduced_p74=sum(r["old_reproduced"] for r in out if r["input_kind"]=="P74"),
        known_P73_failure_rows=len(p73_failures),exact_text_overlap=pack["P74_P93_text_overlap"],
        normalized_numbered_overlap=sum(bool(r["shared_numbering_exact_old_matches"]) for r in new),
        p93_relative_dof=Counter(r["family"]["relative_translation_dof"] for r in new),p93_lift=Counter(str(r["periodic_lift"]) for r in new),
        max_edge_residual=max(r["diagnostics"]["edge_residual"] for r in out),
        max_system_residual=max(r["diagnostics"]["system_residual"] for r in out),
        min_rank_deficit_hist=0, statuses=Counter(r["status"] for r in out),**usage(start,c)))
    print("Matrix and families verified",len(new),len(old),flush=True)


if __name__=="__main__":
    main()
