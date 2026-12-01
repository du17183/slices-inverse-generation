"""Recover the historical view manifolds and link deployable edge-only candidates."""
from collections import Counter, defaultdict
from common104 import *
from equivalent_view_validator import *

def main():
    archived = rows(asset(103,"manifests/P103_equivalent_view_manifest.csv"))
    raw_anchor = {r["Group_ID"]: r for r in rows(asset(26, "reports/P26_dataset_A_manifest.csv"))}
    admit = defaultdict(list)
    output = []
    conflict, known_test = rejected_families()
    blocked = conflict | known_test
    history = [r for r in archived if r["split"]=="train" and r["usable_alt"]=="True"]
    assert len(history) == 6904 and len({r["structure_id"] for r in history}) == 1734
    p29_usable = Counter()

    def inspect(g, split, source, ori, alt, e3, family=None):
        record = dict(structure_id=g, material_id=raw_anchor[g]["Source_Material_IDs"],
                      original_slices=ori, alternative_slices=alt, original_sha256=th(ori),
                      alternative_sha256=th(alt), source=source, split=split,
                      level3_result=e3, historical_family=family)
        check = verify(ori, alt)
        record.update(check)
        if check["level2_result"] != "CERTIFIED" and source == "P103_ALT":
            assert family == "CERTIFIED"
            record["archived_periodic_graph_result"] = "CERTIFIED_P103_GENERAL"
            record["admission_status"] = "EXCLUDE_OUTSIDE_EDGE_ONLY_TREATMENT"
        elif g in blocked and check["type"] != "ORIGINAL":
            record["admission_status"] = "QUARANTINE_HISTORICAL_E3_OR_TEST_ENDPOINT"
        elif check.get("c2") != "PASS":
            record["admission_status"] = "EXCLUDE_C2_OR_SCOPE"
        elif check["type"] == "ORIGINAL":
            record["admission_status"] = "ANCHOR_OR_IDENTITY_ONLY"
        elif alt in admit[g]:
            record["admission_status"] = "DUPLICATE_OF_PRIOR_VIEW"
        else:
            record["admission_status"] = "ELIGIBLE_TRAIN" if split=="train" else "ELIGIBLE_HELDOUT_ONLY"
            admit[g].append(alt)
        output.append(record)

    for row in history:
        g = row["structure_id"]
        assert row["level1"] == row["level2"] == row["E3_for_training"] == "CERTIFIED"
        assert row["original_slices"] == raw_anchor[g]["SLICES"]
        assert th(row["view_slices"]) == row["view_slices_sha256"]
        inspect(g,"train","P103_ALT",row["original_slices"],row["view_slices"],
                "CERTIFIED_FROZEN_P29",family=row["level2"])
        p29_usable[output[-1]["admission_status"]] += 1

    p63 = load(asset(63,"manifests/input_lock.json"))
    for split, source in p63["views"].items():
        p = Path(source["path"])
        assert sha(p)==source["sha"]
        for row in load(p):
            g = row["group"]
            ori, alt = text(row["A0"]), text(row["A1"])
            assert ori == raw_anchor[g]["SLICES"] and raw_anchor[g]["Split"] == split
            inspect(g,split,"P62_A1_FROZEN_RANDOM_EVENTS",ori,alt,"NOT_VERIFIED_FOR_P62_REORDER")

    conflicts = [r for r in rows(asset(29,"data/all_geometry_pair_flags.csv")) if r["group"] in conflict]
    emit(R/"P104_quarantined_geometry_pairs.csv", conflicts)
    emit(M/"P104_equivalence_admission.csv", output)
    save(D/"P104_valid_view_sets.json", dict(admit))
    results = dict(
        historical_alt=6904, historical_groups=1734, historical_level2=6904, historical_level3_receipts=6904,
        p103_edge_only_disposition=dict(p29_usable), isolated_pair_rows=len(conflicts), isolated_pair_groups=sorted(conflict),
        test_endpoint_groups=sorted(known_test), census=[
            dict(source=source, split=split, disposition=st, n=n)
            for (source,split,st),n in sorted(Counter((r["source"],r["split"],r["admission_status"]) for r in output).items())],
        admitted_by_split={s:sum(len(v) for g,v in admit.items() if raw_anchor[g]["Split"]==s)
                           for s in ("train","val","test")},
        groups_by_split={s:sum(bool(v) for g,v in admit.items() if raw_anchor[g]["Split"]==s)
                           for s in ("train","val","test")},
        rows=len(output))
    save(D/"admission.json",results)
    print(results,flush=True)

if __name__ == "__main__":
    main()
