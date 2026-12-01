"""Bind archive files and independently check the P103 analysis denominators."""
from collections import Counter, defaultdict
from statistics import mean
from common103 import *

history = {
    20: ["reports/P20_frozen_representation_probe.md", "data/embedding_manifest.json"],
    26: ["reports/P26_test_leakage_audit.md"],
    29: ["data/view_lock.json", "data/train_views.json", "data/validation_views.json",
         "data/historical_11_view_pairs.csv", "reports/P29_decision.md"],
    37: ["reports/P37_decision.md"],
    53: ["data/graph_audit.json"],
    62: ["metrics/validation_init.json", "metrics/split_collisions.json"],
    63: ["metrics/validation_init.json", "reports/P63_final_decision.md"],
    66: ["reports/P66_final_decision.md"],
    67: ["reports/P67_final_decision.md"],
    82: ["reports/P82_final_decision.md"],
    83: ["reports/P83_final_decision.md"],
    96: ["reports/P96_final_decision.md"],
    101: ["reports/P101_final_decision.md"],
    102: ["reports/P102_final_decision.md", "data/D20000.jsonl", "data/P102_same_E2_differing_E3.json"],
}
receipts = []
for stage, relatives in history.items():
    for rel in relatives:
        path = P[stage] / rel
        actual = sha(path)
        expected = index(P[stage]).get(rel)
        assert expected is None or actual == expected, path
        receipts.append({"path": str(path), "sha256": actual,
                         "old_signed_inventory": "MATCH" if expected else "NOT_LISTED"})
csvout(M / "P103_historical_source_sha256.csv", receipts)

roster = rows(M / "P103_structure_identity_manifest.csv")
views = rows(M / "P103_equivalent_view_manifest.csv")
d_ids = set()
d_hashes = set()
d_raw = set()
for row in stream(P[102] / "data/D20000.jsonl"):
    d_ids.add(row["sample_id"])
    d_hashes.update(row["source_cif_sha256_candidates"])
    if row["cif_sha256"]:
        d_hashes.add(row["cif_sha256"])
    d_raw.add(row["raw_sha256"])
assert len(d_ids) == 20000
leak = {}
for split in ("train","val","test"):
    members = [r for r in roster if r["split"] == split]
    leak[split] = {"groups": len(members),
                   "same_id_with_D20000": sum(r["structure_id"] in d_ids for r in members),
                   "same_cif_sha_with_D20000": sum(r["cif_sha256"] in d_hashes for r in members),
                   "same_original_slices_sha_with_D20000": sum(r["original_slices_sha"] in d_raw for r in members)}
assert leak["val"]["same_id_with_D20000"] == leak["test"]["same_id_with_D20000"] == 0
assert leak["val"]["same_cif_sha_with_D20000"] == leak["test"]["same_cif_sha_with_D20000"] == 0
assert leak["val"]["same_original_slices_sha_with_D20000"] == leak["test"]["same_original_slices_sha_with_D20000"] == 0
alternate = [r for r in views if r["usable_alt"] == "True"]
assert len(alternate) == 7788
assert all(r["level1"] == "CERTIFIED" and r["level2"] == "CERTIFIED" for r in alternate)
scope = Counter((r["split"], r["admitted_for_historical_roster"], r["level2"]) for r in views)
hist = defaultdict(list)
for r in rows(R / "P103_P93_single_view_NLL.csv"):
    hist[r["method"]].append(float(r["canonical_only_nll"]))
requests = rows(R / "P103_rollout_per_request.csv")
assert len(requests) == len({(r["cohort"], r["sample_id"]) for r in requests}) == 13500
assert Counter(r["cohort"] for r in requests) == {"P93": 6000, "P101": 7500}
assert read(D / "P103_equivalence_audit.json")["cross_split_exact_keys"] == []
assert len(rows(R / "P103_literature_catalog.csv")) >= 40
assert len(rows(D / "P103_diagnostic_transforms.csv")) == 56
write(M / "P103_final_verification.json", {
    "rows": {"roster": len(roster), "views": len(views), "rollouts": len(requests), "admitted_alternates": len(alternate)},
    "archive_source_hash_receipts": len(receipts),
    "p102_D20000_exact_crosscheck": leak,
    "view_certificate_scope": [list(k) + [v] for k, v in sorted(scope.items())],
    "P93_archived_canonical_NLL_mean_across_training_seeds": {k: mean(v) for k, v in hist.items()},
    "generation_or_neural_forward_in_P103": False,
})
