"""Check archived lineage, graph certificates and the group-safe split."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json

import numpy as np
from pymatgen.core import Structure
from slices.core import SLICES

from constructive_identifiability import ds_record, label_pattern
from geometry_groups import matchers
from p20_common import OUT, actual_encoder, graph_of, old_orbits, read, rows, stable_number, store
from periodic_graph_validator import parse_text
from periodic_relation import check_witness, relation


def verify_archive():
    records = rows(OUT / "periodic_graph_groups.csv")
    by_id = {record["structure_id"]: record for record in records}
    assert len(records) == len(by_id) == 2379
    with gzip.open(OUT / "source_cifs.jsonl.gz", "rt") as archive:
        source = {entry["id"]: entry for entry in map(json.loads, archive)}
    assert source.keys() == by_id.keys()
    for name, record in source.items():
        assert hashlib.sha256(record["original_CIF"].encode()).hexdigest() == record["source_sha"]
        assert record["source_sha"] == by_id[name]["cif_sha256"]
        assert record["source_index"] == int(by_id[name]["cif_index"])
    for key in ("G_cluster", "isolation_bucket"):
        assignments = defaultdict(set)
        for record in records:
            if record[key]:
                assignments[record[key]].add(record["new_split"])
        assert all(len(splits) == 1 for splits in assignments.values())
    assert Counter(record["new_split"] for record in records) == {
        "train": 1902, "validation": 238, "test": 238, "unsupported": 1,
    }
    return source, records


def verify_graph(witness, first, second):
    assert check_witness(first, second, witness["mapping"], witness["basis"], witness["gauge"])


def verify_certificate_files(source):
    p19 = {record["structure_id"]: record for record in old_orbits()}
    base = OUT / "multimodal_geometry_examples"
    for record in rows(OUT / "targeted_GZ_pair_search.csv"):
        if record["status"] == "EQUIVALENT":
            first, second = (graph_of(p19[record[key]], False) for key in ("a", "b"))
            verify_graph(json.loads(record["witness"]), first, second)
    for folder in sorted(base.glob("real_GZ_*")):
        evidence = read(folder / "evidence.json")
        for side in ("a", "b"):
            assert (folder / (side + ".cif")).read_text() == source[evidence["structure_" + side]]["original_CIF"]
    encoder = SLICES(graph_method="econnn", relax_model="none")
    no_scale, _ = matchers()
    count = strengths = 0
    for path in sorted((base / "constructed").glob("*/certificate.json")):
        record = read(path)
        assert record["anchor_cif_sha"] == source[record["anchor"]]["source_sha"]
        assert record["kind"] == "CONSTRUCTED_NOT_INDEPENDENT_CIF"
        first, second = (parse_text(record[key]) for key in ("old_text", "new_text"))
        verify_graph(record["witness_text"], first, second)
        if record["GZSOMV_retained"]:
            a, b = (Structure.from_file(path.parent / name) for name in (
                "anchor_encoding_cell.cif", "counterfactual_encoding_cell.cif",
            ))
            results = [actual_encoder(structure, encoder) for structure in (a, b)]
            for cell, graph, serialized, _, error in results:
                assert graph and serialized and not error
                assert all(stable_number(cell, t) == record["group"] for t in (.01, .05))
            assert relation(results[0][1], results[1][1])[0] == "EQUIVALENT"
            assert relation(results[0][2], results[1][2])[0] == "EQUIVALENT"
            assert not no_scale.fit(a, b)
            assert abs(a.volume / b.volume - 1) <= 1e-8
            assert np.allclose(a.lattice.metric_tensor, b.lattice.metric_tensor, rtol=1e-8, atol=1e-8)
            sg_a, standard_a, _ = ds_record(results[0][0])
            sg_b, standard_b, _ = ds_record(results[1][0])
            assert sg_a.hall_number == sg_b.hall_number
            assert label_pattern(standard_a) == label_pattern(standard_b)
            strengths += 1
        count += 1
    assert (count, strengths) == (25, 3)


def stratify():
    grouped = rows(OUT / "orbit_multiplicity.csv")
    summary = Counter()
    for row in grouped:
        for column in ("crystal_system", "exact_space_group"):
            for stratum in json.loads(row[column]):
                if stratum is None:
                    continue
                key = (row["input_condition"], column, str(stratum))
                size = int(row["n_input_members"])
                ambiguous = int(row["n_orbit_size_patterns"]) > 1
                summary[key, "groups_intersecting_stratum"] += 1
                summary[key, "repeat_groups_intersecting_stratum"] += int(size > 1)
                summary[key, "ambiguous_groups_intersecting_stratum"] += int(ambiguous)
    fields = ("groups_intersecting_stratum", "repeat_groups_intersecting_stratum", "ambiguous_groups_intersecting_stratum")
    strata = sorted({key for key, _ in summary})
    table = [
        dict(condition=key[0], stratification=key[1], stratum=key[2],
             **{k: summary[key, k] for k in fields})
        for key in strata
    ]
    assert all(row[fields[1]] == 0 for row in table if row["condition"] == "GZS")
    csv_path = OUT / "orbit_stratified.csv"
    if csv_path.exists():
        assert rows(csv_path) == [{k: str(v) for k, v in row.items()} for row in table]
    else:
        store(csv_path, table)
    return len(table)


if __name__ == "__main__":
    source, records = verify_archive()
    verify_certificate_files(source)
    strata = stratify()
    phase_a = read(OUT / "A_summary.json")
    assert sum(row["n"] for row in phase_a["stages"].values()) == 304
    assert sum(row["n_valid"] for row in phase_a["stages"].values()) == 290
    assert all(row["same_algorithm"] == row["n_valid"] for row in phase_a["stages"].values())
    print(f"PASS: {len(records)} raw CIF SHA, 25 constructed text witnesses, "
          f"3 saved full-condition pairs re-encoded and checked for equal Wyckoff/Gram, 2 independent real GZ graph witnesses, "
          f"no observed-G or isolation-bucket split overlap, {strata} orbital strata, 290 same-cell graph comparisons")
