"""Verify audit deliverables and the archived-output contracts on CPU."""
import ast
import csv
import hashlib
import math
import re
from pathlib import Path

root=Path(__file__).resolve().parents[1]
reports=root/"reports"


def records(name):
    with (reports/f"P98_{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


seed=records("seed_level_results")
main=[r for r in seed if r["cohort"]=="P93/P96"]
assert len(main)==12 and sum(int(r["requests"]) for r in main)==6000
p97=[r for r in seed if r["cohort"]=="P97_target_macro"]
assert len(p97)==12 and sum(int(r["requests"]) for r in p97)==9600
assert sum(int(r["requests"]) for r in seed if r["cohort"]=="P92_C0_descriptive")==300
for arm,base,expected in (("PRA-MLE","MLE",(54,54,52,60)),("PRA-K2","K2",(45,44,48,54))):
    a=[r for r in main if r["arm"]==arm]
    b=[r for r in main if r["arm"]==base]
    assert all(x["seed"]==y["seed"] for x,y in zip(a,b,strict=True))
    values=tuple(sum(int(x[k])-int(y[k]) for x,y in zip(a,b,strict=True)) for k in
                 ("CIF_written","qualified_CIF","reasonable_unique","common_novel_unique"))
    assert values==expected
    assert all(int(x["reasonable_unique"])>int(y["reasonable_unique"]) for x,y in zip(a,b,strict=True))

ptr=records("pointer_distance_results")
compare={p["arm"]:p for p in ptr if p["seed"]=="pooled_9301_9303" and p["stratum"]==">96"}
assert all(int(r["n"])==11012 for r in compare.values())
assert round(100*float(compare["PRA-MLE"]["pointer_top1"]),2)==9.14
for arm, expected in (("PRA-MLE",9.13),("PRA-K2",13.70)):
    scores=[float(r["pointer_top1"]) for r in ptr if r["arm"]==arm and
            r["stratum"]==">96" and r["seed"] in {"9301","9302","9303"}]
    assert len(scores)==3 and round(100*sum(scores)/3,2)==expected
assert round(100*float(compare["PRA-K2"]["pointer_top1"]),2)==13.70
assert len([r for r in records("pointer_candidate_analysis") if r["stratum_type"]=="first_second_same_node"])==7

time={r["arm"]:r for r in records("compute_efficiency") if r["cohort"]=="P97" and r["seed"]=="pooled"}
assert all(int(r["requests"])==2400 and int(r["batches"])==120 for r in time.values())
assert round(100*(float(time["PRA-K2"]["mean_ms"])/float(time["K2"]["mean_ms"])-1),2)==17.47
assert all(math.isclose(float(r["unique_per_min"]),60*int(r["unique_count"])/float(r["wall_s"])) for r in time.values())

lit=records("reference_method_comparison")
assert len(lit)==len(set(r["identifier"] for r in lit))==23
assert all(r["primary_url"].startswith("https://") for r in lit)
assert len(list(reports.glob("P98_*.md")))==13
assert len(list(reports.glob("P98_*.csv")))==5
assert len(re.findall(r"^\d+\. \*\*", (reports/"P98_final_decision.md").read_text(), re.M))==20
for p in (root/"src").glob("*.py"):
    ast.parse(p.read_text(),str(p))
for p in list(reports.glob("*.md"))+[root/"README.md",root/"manifests/source_index.md"]:
    for target in re.findall(r"\]\(([^)]+)\)",p.read_text()):
        if target.startswith(("http","mailto","\x23")):
            continue
        local=target.split(":")[0]
        if local=="SHA256SUMS":
            continue
        assert (p.parent/local).exists(),(p,local)
for line in (root/"manifests/protocol.sha256").read_text().splitlines():
    h,p=line.split()
    assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
with (root/"manifests/input_sha256.csv").open(newline="") as file:
    inputs=list(csv.DictReader(file))
assert len(inputs)==len({r["path_relative_to_project"] for r in inputs})
assert len([r for r in inputs if r["status"]=="NO_ENTRY"])==1
assert not any(r["status"]=="MISMATCH" for r in inputs)
print("PASS: 13 Markdown reports, 5 delivery CSVs, 20 questions, 23 literature records, all local links, frozen cohort and latency checks")
print(f"Historical input records: {len(inputs)}, SHA matches: {sum(r['status']=='MATCH' for r in inputs)}, identity-matched validation asset without P92–P97 parent entry: 1")
