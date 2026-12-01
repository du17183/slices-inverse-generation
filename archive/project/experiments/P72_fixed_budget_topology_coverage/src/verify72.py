"""Check the P72 delivery against the saved protocol and archived identities."""

from collections import Counter, defaultdict
import gzip
import json
import re

from common72 import ARMS, BUDGETS, H, N, cpu, read, rows, sha


def check_reports():
    protocol = (H / "manifests/user_protocol.md").read_text()
    deliverables = set(re.findall(r"`(reports/P72_[\w.]+)`", protocol))
    assert len(deliverables) == 25, deliverables
    assert all((H / name).stat().st_size > 0 for name in deliverables)
    final = (H / "reports/P72_final_decision.md").read_text()
    assert re.findall(r"^(\d+)\. ", final, re.M) == [str(i) for i in range(1, 25)]
    markdown = [H / "README.md", H / "figures/README.md"]
    markdown.extend(H.glob("reports/*.md"))
    for document in markdown:
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" not in link:
                target = link.split("#")[0]
                if target == "SHA256SUMS" and not (H / target).exists():
                    continue
                assert (document.parent / target).exists(), (document, target)
    assert read("figures/coverage.alignment.json")["verdict"] == "PASS"
    for filename in ("pdf_collisions.log", "pdf_text.log"):
        assert "verdict: PASS" in (H / "figures" / filename).read_text()
    print(f"PASS {len(deliverables)} specified files, 24 answers, relative links, and figure QA")


def check_provenance():
    lineage = rows("structure_identity/request_lineage.csv")
    pairs = defaultdict(dict)
    for row in lineage:
        assert row["arm"] not in pairs[row["request_id"]], row["sample_id"]
        pairs[row["request_id"]][row["arm"]] = row
    assert len(lineage) == 3000 and len(pairs) == 1500
    for pair in pairs.values():
        assert set(pair) == set(ARMS)
        for field in ("rng_seed", "condition", "group", "seed", "weight"):
            assert pair["C0"][field] == pair["C2"][field], (field, pair)
    expected = {(row["sample_id"], int(row["rng_seed"])) for row in lineage}
    assert len({(row["group"], row["rng_seed"]) for row in lineage}) == 135
    assert len({row["rng_seed"] for row in lineage}) == 135
    assert len({row["group"] for row in lineage}) == 135
    for name in ("P71_natural_generation", "P71_natural_outcomes"):
        with gzip.open(H / f"historical_audit/{name}.jsonl.gz", "rt") as stream:
            archived = [json.loads(line) for line in stream]
        assert len(archived) == len(expected)
        assert {(x["sample_id"], x["rng_seed"]) for x in archived} == expected
    cif_index = rows("structure_identity/CIF_index.csv")
    assert len({row["sample_id"] for row in cif_index}) == len(cif_index) == 1752
    lineage_by_id = {row["sample_id"]: row for row in lineage}
    for record in cif_index:
        assert record["sample_id"] in lineage_by_id
        assert sha(record["path"]) == record["sha256"], record["path"]
    input_files = read("manifests/source_files.json")
    for record in input_files:
        assert sha(record["path"]) == record["sha256"], record["path"]
    print(f"PASS 3,000 requests in 1,500 pairs, 1,752 CIF SHAs, {len(input_files)} input SHAs")


def check_budget():
    draws = rows("fixed_budget/finite_population_draws.csv")
    modes = {"random", "request_group", "condition", "nodes"}
    assert {row["mode"] for row in draws} == modes
    assert Counter((r["mode"], int(r["B"]), r["arm"]) for r in draws) == {
        (mode, b, arm): N for mode in modes for b in BUDGETS for arm in (*ARMS, "C2-C0")
    }
    assert all(int(r["E2"]) == int(r["E3"]) == int(r["B"]) for r in draws if r["arm"] in ARMS)
    boot = rows("statistics/paired_budget_bootstrap.csv")
    assert Counter(int(row["B"]) for row in boot) == {0: N, 100: N, 200: N, 300: 1809}
    assert len(rows("statistics/paired_request_bootstrap.csv")) == N
    archived = rows("fixed_budget/P69_independent_draws.csv")
    assert Counter(r["arm"] for r in archived) == {name: N for name in ("R0", "R1", "R2", "R3", "R4")}
    assert all(r["E2"] == r["E3"] == "486" for r in archived)
    print("PASS four fixed-budget modes, paired request-group support and independent P69 scope")


if __name__ == "__main__":
    cpu()
    check_reports()
    check_provenance()
    check_budget()
