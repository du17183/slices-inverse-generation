"""Verify the P95 result bundle without invoking reconstruction or evaluators."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re

from common95 import CORE, EXP, HOME, P, ROOT, cpu, digest, dump, emit, read, rows

csv.field_size_limit(8 * 1024 * 1024)
REPORTS = HOME / "reports"
MANIFESTS = HOME / "manifests"
REPORT_NAMES = (
    "data_integrity_audit", "generation_funnel_analysis", "reconstruction_failure_attribution",
    "paired_reconstruction_replay", "model_vs_backend_attribution", "property_conditioning_attribution",
    "internal_condition_path_analysis", "model_evaluator_data_bottleneck",
    "reconstruction_backend_recommendation", "next_algorithm_recommendation", "final_decision",
)
CSV_NAMES = (
    "unified_request_index", "recomputed_funnel", "reconstruction_error_catalog",
    "reconstruction_replay_results", "property_distribution_results",
    "evaluator_disagreement", "evidence_provenance",
)


def seal_index(path):
    return {rel: sha for sha, rel in (line.split("  ", 1) for line in path.read_text().splitlines())}


def extend_provenance(history, replay):
    path = REPORTS / "P95_evidence_provenance.csv"
    actual = {r["path"]: r for r in rows(path)}
    frozen = {r["path"]: r for r in rows(P[94] / "manifests/input_sha256.csv")}
    files = {
        **{P[edition] / "SHA256SUMS": "parent_hash_manifest" for edition in (92, 93, 94)},
        **{P[75] / "regression" / name: "P75 archived regression" for name in ("eos_34.csv", "gfnff.csv", "history_145.csv")},
        P[94] / "manifests/input_sha256.csv": "P94 evidence index",
        P[94] / "reports/P94_recomputed_per_request_results.csv": "P94 per-request baseline",
        EXP / "P17_cross_attention/src/structure_eval.py": "frozen structure comparison",
        EXP / "P62_serialization_marginal_likelihood/src/reconstruct62.py": "historical reconstruction wrapper",
        CORE / "config/parameters.ini": "backend config, if shipped separately",
    }
    for p in sorted((ROOT / "runtime/cache/slices_nequip").glob("NequIP-OAM-[SL]-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth")):
        files[p] = "replay OAM-S geometry" if "OAM-S" in p.name else "OAM-L identity only, disabled in certified replay"
    for path_obj, role in files.items():
        if path_obj.is_file():
            actual[str(path_obj)] = dict(path=str(path_obj), sha256=digest(path_obj), role=role, verification="direct_SHA256")
    for item in history:
        path_str = item["model_path"]
        if path_str not in actual:
            sealed = frozen[path_str]
            assert sealed["sha256"] == item["model_sha"]
            actual[path_str] = dict(path=path_str, sha256=sealed["sha256"], role="historical generator checkpoint",
                                    verification="P94 boundary and original generation weight identity, no model forward")
    history_by_id = {row["id"]: row for row in history}
    for item in replay["results"]:
        if item["original_cif_sha"]:
            key = history_by_id[item["generation_row"]]["cif"]
            assert digest(key) == item["original_cif_sha"]
            actual[key]["verification"] = "replay historic CIF byte rehash, P94 seal"
    emit(path, sorted(actual.values(), key=lambda row: row["path"]))


def check_replay(replay, history):
    planned = read(MANIFESTS / "replay_roster.json")
    roster = {(pair["pair"], row["id"]): row for pair in planned["pairs"] for row in pair["rows"]}
    assert len(roster) == 48
    assert len({digest_string(row["raw"]) for row in roster.values()}) == 48
    receipts = replay["results"]
    assert len(receipts) == 96
    assert len({(r["pair"], r["generation_row"], r["repeat"]) for r in receipts}) == 96
    assert Counter(r["status"] for r in receipts) == {"FULL_ENDPOINT": 48, "RECONSTRUCTION_FAIL": 48}
    assert all(r["P0_evaluation"] == "DISABLED_AFTER_GEOMETRY" for r in receipts)
    assert len(rows(REPORTS / "P95_reconstruction_replay_results.csv")) == 96
    for r in receipts:
        row = roster[r["pair"], r["generation_row"]]
        assert r["input_sha256"] == digest_string(row["raw"])
        assert r["status"] == row["status"]
        observed = r["matrix"]
        if observed and observed.get("matrix_sha"):
            assert digest(Path(r["repeat_folder"]) / "matrix_observed.npz") == observed["matrix_sha"]
        if r["full_cif"]:
            assert digest(r["cif_file"]) == r["cif_sha256"] == row["cif_sha"]
    assert len(replay["per_input"]) == 48
    assert all(r["child_status_pair"] and r["parser_same"] for r in replay["per_input"])
    assert sum(r["repeat_E3"] is True for r in replay["per_input"]) == 24
    assert len(history) == 8_100


def digest_string(value):
    return sha256(value.encode()).hexdigest()


def verify_prepared():
    cpu()
    for n in ("prereg", "replay_roster", "replay_energy_boundary"):
        for rel, h in seal_index(MANIFESTS / f"{n}.sha256").items():
            assert digest(HOME / rel) == h
    history = read(MANIFESTS / "history_rows.json")
    assert Counter(r["edition"] for r in history) == {92: 2100, 93: 6000}
    assert len({r["id"] for r in history}) == len(history)
    index = rows(REPORTS / "P95_unified_request_index.csv")
    assert {r["id"] for r in index} == {r["id"] for r in history}
    detached = [r for r in history if r["edition"] == 93 and r["native"] and r["quotient_components"] > 1]
    assert len(detached) == 199 and all(not r["full"] for r in detached)
    shape_counts = Counter(r["edition"] for r in history if r["failure_attribution"] == "P74_ARC_RHS_MISMATCH")
    assert shape_counts == {92: 88, 93: 194}
    replay = read(MANIFESTS / "replay_completed.json")
    check_replay(replay, history)
    extend_provenance(history, replay)
    archived = {"P92": digest(P[92] / "SHA256SUMS"), "P93": digest(P[93] / "SHA256SUMS"),
                "P94": digest(P[94] / "SHA256SUMS")}
    for n in (92, 93, 94):
        md = P[n] / "README.md"
        seal = seal_index(P[n] / "SHA256SUMS")
        if md.name in seal:
            assert digest(md) == seal[md.name]
    dump(MANIFESTS / "cpu_resource_ledger.json", dict(
        host="compute-1", gpu_hours=0, cuda_initialized=False, historical_slices=48,
        cpu_process_workers=replay["workers"], threads_per_worker=1,
        affinity_configuration="numerical libraries 1 thread; core pinning not requested",
        immutable_io_pool_max_threads=10,
        completed_replay_receipts=len(replay["results"]), completed_replay_calls_cpu_s=replay["cpu_seconds"],
        persistent_pass_wall_s=replay["wall_s"], reused_cold_receipts=sum(r["reused_cold_receipt"] for r in replay["results"]),
        timing_scope="replay CPU sum excludes parent I/O, compilation and startup. Persistent wall includes its setup but excludes the earlier cold start attempt.",
        resource_preflight="logs/preflight.log",
        preserved_initial_interruption=["logs/replay_preflight_interrupted.log", "replay_preflight_interrupted/"],
        preserved_cold_launch=["logs/replay_cold_launch_attempt.log", "replay/"],
        p0_evaluation="disabled during all verified old SLICES replays",
        training_runs=0, transformer_generation_runs=0, alignn_predictions=0, dft_calls=0))
    return archived


def finish(archived):
    for name in CSV_NAMES:
        assert rows(REPORTS / f"P95_{name}.csv"), name
    for name in REPORT_NAMES:
        file = REPORTS / f"P95_{name}.md"
        body = file.read_text()
        assert body.strip(), file
        for link in re.findall(r"\]\(([^()]+)\)", body):
            if re.match(r"https?://|#", link):
                continue
            rel = re.sub(r":\d+$", "", link.split("#", 1)[0])
            assert (file.parent / rel).exists(), (file.name, rel)
    body = (REPORTS / "P95_final_decision.md").read_text()
    assert len(re.findall(r"^## 表[一二三四五六]", body, re.M)) == 6
    assert re.findall(r"^(\d+)\. 【", body, re.M) == list(map(str, range(1, 21)))
    dump(MANIFESTS / "verification.json", dict(status="PASS", reports=len(REPORT_NAMES),
         csvs=len(CSV_NAMES), historical_requests=8100, replay_calls=96,
         matched_replay_inputs=48, exact_historic_CIF_inputs=24, p93_verified_P74_exceptions=194,
         gpu_hours=0, final_questions=20, source_manifest_sha256=archived,
         prior_seals=["prereg", "replay_roster", "replay_energy_boundary"]))


if __name__ == "__main__":
    archived = verify_prepared()
    from report95 import main
    main()
    finish(archived)
    print("PASS evidence verification")
