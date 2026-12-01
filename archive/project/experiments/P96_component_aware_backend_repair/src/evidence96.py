"""Read-only historical identity and sealed P96 cohorts."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import os
import resource
import time

from common95 import EXP, ROOT, P, CORE, digest, dump, emit, ident, read, rows

HERE = Path(__file__).resolve().parents[1]
HIST = next(EXP.glob("P95_*"))
M = HERE / "manifests"
D = HERE / "data"
R = HERE / "reports"
SHA_REPO = "94ef8e079b69c37138159805e3c701b8df87a5d7"


def cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU process requires CUDA_VISIBLE_DEVICES to be empty")


def hash_text(text):
    return sha256(text.encode()).hexdigest()


def load_verified(directory, names):
    seal = {rel.removeprefix("./"): h for h, rel in (line.split("  ", 1) for line in (directory / "SHA256SUMS").read_text().splitlines())}
    for rel in names:
        assert digest(directory / rel) == seal[rel], (directory, rel)
    return [directory / rel for rel in names]


def evidence(row):
    return dict(sample_id=row["id"], request_id=row["request"], edition=row["edition"], arm=row["arm"], seed=row["seed"],
                input_sha256=hash_text(row["raw"]), graph_cert_sha256=row.get("parser_hash"), nodes=row.get("nodes_exact"),
                edges=row.get("edges_exact"), quotient_components=row.get("quotient_components"), axis_count=row.get("axis_count"),
                periodic_lift=row.get("periodic_lift_components"), raw_slices=row["raw"], original_status=row["status"],
                old_worker_receipt=row.get("raw_receipt"), old_worker_log=row.get("worker_log"),
                old_worker_log_sha256=row.get("worker_log_sha"), old_cif=row.get("cif"), old_cif_sha256=row.get("cif_sha"),
                original_exception=row.get("reconstruct_error"), frozen_reconstruction_seed=row["reconstruction_rng_seed"])


def usage(start, cpu_start):
    return dict(wall_s=time.monotonic()-start, cpu_s=time.process_time()-cpu_start,
                peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def freeze():
    cpu()
    paths = []
    paths += load_verified(HIST, ["manifests/history_rows.json", "manifests/replay_roster.json", "manifests/replay_completed.json",
        "reports/P95_reconstruction_failure_attribution.md", "reports/P95_paired_reconstruction_replay.md",
        "reports/P95_reconstruction_backend_recommendation.md", "reports/P95_model_vs_backend_attribution.md",
        "reports/P95_final_decision.md", "reports/P95_data_integrity_audit.md", "reports/P95_evidence_provenance.csv"])
    paths += load_verified(P[73], ["reports/P73_final_decision.md", "reports/P73_per_request_failure_attribution.csv",
                                  "reports/P73_cpu_verifier_results.md", "manifests/C0_C2_original_generation.jsonl.gz"])
    paths += load_verified(P[74], ["reports/P74_final_decision.md", "connectivity/disconnected_145.csv",
                  "periodic_graph/disconnected_145.json", "reconstruction/connected_controls.json", "src/matrix74.py", "src/synthetic74.py"])
    paths += load_verified(P[75], ["reports/P75_final_decision.md", "src/component_reconstructor.py",
                  "gfnff_patch/guarded_targets.py", "gfnff_patch/summary.json", "gfnff_patch/actual_target_spectra.json",
                  "regression/eos_34.csv", "regression/history_145.csv", "regression/connected_145.csv", "synthetic_tests/geometry.json"])
    paths += load_verified(P[75], [str(p.relative_to(P[75])) for p in sorted((P[75] / "gfnff_patch").glob("*.npz"))])
    paths += [ROOT / "scripts/evaluate.py", ROOT / "configs/development.json", *(CORE / n for n in
         ("core.py", "tobascco_net.py", "relax_backends.py", "gfnff_helper.py")), *(P[n] / "SHA256SUMS" for n in (73,74,75,92,93,94)), HIST / "SHA256SUMS"]
    emit(M / "P96_primary_inputs_sha256.csv", (dict(path=str(p),sha256=digest(p)) for p in sorted(set(paths))))
    archive = read(HIST / "manifests/history_rows.json")
    assert Counter(r["edition"] for r in archive)=={92:2100,93:6000}
    history = {r["id"]:r for r in archive}
    assert len(history)==8100
    old = read(P[74] / "periodic_graph/disconnected_145.json")
    by_sha=defaultdict(list)
    for r in old:
        by_sha[hash_text(r["original_slices"])].append(r["sample_id"])
    p75 = {r["id"]:r for r in rows(P[75] / "regression/history_145.csv")}
    assert len(p75)==len(old)==145 and set(p75)=={r["sample_id"] for r in old}
    assert all(p75[r["sample_id"]]["input_sha256"]==ident(r["raw_token_ids"]) for r in old)
    group = [r for r in archive if r["edition"]==93 and r["native"] and r["quotient_components"]>1]
    matrix = [r for r in group if r["failure_attribution"]=="P74_ARC_RHS_MISMATCH"]
    assert len(group)==199 and len(matrix)==194
    def overlap(r):
        a=by_sha[hash_text(r["raw"])]
        return dict(P74_exact_same_text=a,P75_exact_same_text=[i for i in a if i in p75],
                    P74_mechanism=("ARC_RHS_MISMATCH" if r in matrix else "NO_EXACT_MECHANISM_LINK"),P93_matrix_failure=r in matrix)
    emit(M / "P96_disconnected_199_manifest.csv",(evidence(r)|overlap(r)|dict(original_failure_category=r["failure_attribution"]) for r in group))
    # The legacy reconstruction runner appends observed matrices and per-request evidence.
    emit(M / "P96_matrix_failure_crosswalk.csv",(evidence(r)|overlap(r)|dict(old_left=r["traceback_shapes"][0],
             old_rhs=r["traceback_shapes"][1],crosswalk_stage="FROZEN_INPUT") for r in matrix))
    roster=read(HIST / "manifests/replay_roster.json")
    replays=read(HIST / "manifests/replay_completed.json")["results"]
    by_id=defaultdict(list)
    for r in replays:
        by_id[r["generation_row"]].append(r)
    selection=[]
    for p in roster["pairs"]:
        for row in p["rows"]:
            r=history[row["id"]]
            assert hash_text(r["raw"])==row["input_sha256"]
            receipt=[dict(source_folder=z["repeat_folder"],matrix=(z["matrix"] or {}).get("matrix_sha")) for z in by_id[r["id"]]]
            assert len(receipt)==2 and all(z["status"]==r["status"] for z in by_id[r["id"]])
            selection.append(evidence(r)|dict(pair=p["pair"],category=p["category"],p95_matrix_receipts=receipt,full=r["full"],reasonable=r["reasonable"],
                                         wall_limit_s=90,opt_contract_sha256=digest(ROOT/"configs/development.json")))
    assert len(selection)==48 and sum(r["full"] for r in selection)==24
    emit(M / "P96_48_regression_manifest.csv", selection)
    dump(M / "cohorts.json",dict(matrix=[r["id"] for r in matrix],disconnected=[r["id"] for r in group],
             historical=[r["sample_id"] for r in selection],historical_success=[r["sample_id"] for r in selection if r["full"]],
             P74_P93_text_overlap=sum(bool(by_sha[hash_text(r["raw"])]) for r in group)))
    frozen=("P96_primary_inputs_sha256.csv","P96_disconnected_199_manifest.csv","P96_matrix_failure_crosswalk.csv","P96_48_regression_manifest.csv","cohorts.json")
    (M / "cohort_inputs.sha256").write_text("".join(f"{digest(M/n)}  manifests/{n}\n" for n in frozen))
    print("Frozen 194/48/199. Source paths:",len(set(paths)),flush=True)


if __name__=="__main__":
    freeze()
