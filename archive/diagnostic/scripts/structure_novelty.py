"""Structure-level novelty within the bundled reference, using official matcher tolerances."""
import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure

from diagnose_graphs import write_csv


def signature(structure):
    return structure.composition.element_composition.reduced_formula


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--decodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True,
                               scale=True, attempt_supercell=False, comparator=ElementComparator())
    references, representatives = defaultdict(list), defaultdict(list)
    rejected_refs = []
    reference_rows = json.loads(args.reference.read_text())
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("once")
        for i, row in enumerate(reference_rows):
            try:
                structure = Structure.from_str(row["cif"], fmt="cif")
                references[signature(structure)].append((i, structure))
            except Exception as exc:
                rejected_refs.append({"index": i, "error": f"{type(exc).__name__}: {exc}"})
        outputs = []
        records = [json.loads(line) for line in args.decodes.read_text().splitlines()]
        for d in sorted(records, key=lambda x: x["candidate_id"]):
            row = {"candidate_id": d["candidate_id"], "decode_status": d["decode_status"]}
            outputs.append(row)
            if d["decode_status"] not in ("FULL_STRUCTURE_RETURNED", "EMBEDDING_ONLY"):
                continue
            try:
                structure = Structure.from_file(d["structures"][-1])
                formula = signature(structure)
                row["comparison_reference_size"] = len(references[formula])
                row["matches_bundled_reference"] = next(
                    (i for i, ref in references[formula] if matcher.fit(structure, ref)), None)
                row["strictly_unseen_in_bundled"] = row["matches_bundled_reference"] is None and not rejected_refs
                peers = representatives[d["decode_status"], formula]
                matched = next((cid for cid, prior in peers if matcher.fit(structure, prior)), None)
                row["generated_cluster_rep"] = matched or row["candidate_id"]
                if matched is None:
                    peers.append((row["candidate_id"], structure))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    args.out.mkdir()
    write_csv(args.out / "structure_novelty.csv", outputs)
    summary = {"reference_count": len(reference_rows), "reference_failures": rejected_refs,
               "warning_types": sorted(set(str(x.category.__name__) for x in events)), "statuses": {}}
    for st in ("FULL_STRUCTURE_RETURNED", "EMBEDDING_ONLY"):
        group = [r for r in outputs if r["decode_status"] == st]
        summary["statuses"][st] = {
            "endpoints": len(group), "measured": sum("generated_cluster_rep" in r for r in group),
            "unique_representatives": sum(r.get("generated_cluster_rep") == r["candidate_id"] for r in group),
            "unseen_all": sum(r.get("strictly_unseen_in_bundled", False) for r in group),
            "unseen_unique": sum(r.get("strictly_unseen_in_bundled", False)
                                 and r.get("generated_cluster_rep") == r["candidate_id"] for r in group),
            "match_reference": sum(r.get("matches_bundled_reference") is not None for r in group),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
