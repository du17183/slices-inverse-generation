"""Check all P22 identities and statistical denominators before archive."""
from collections import Counter
import csv
import gzip
import json
import re

from common import DESIGN,HERE,ROOT,load,records,sha,write


def adapters(source):
    prior=ROOT/"experiments/P21_condition_curriculum/data"
    at_gate=load(HERE/"data/adapter_cpu_gate.json")
    assert at_gate["status"]=="PASS"
    assert at_gate["arms"]["A2_RBF"]["n_parameters"]==4096
    assert at_gate["arms"]["A1_MLP"]["n_parameters"]==4112
    score=load(HERE/"data/adapter_comparison.json")
    assert score["point"]["positive_near"]["n"]==103 and score["status"]=="STOP"
    assert score["maximum_zero_label_nll_diff_vs_P21"]==0
    for seed in DESIGN["seeds"]:
        references=load(prior/f"frozen_bandgap_{seed}.json")["groups"]
        expected={r["group"] for r in references}
        budget=[]
        for arm in ("M0","A0L","A1_MLP","A2_RBF"):
            ev=load(HERE/f"data/{arm}_seed{seed}.json")
            assert ev["frozen_state_digest_before"]==ev["frozen_state_digest_after"]
            assert sha(ROOT/ev["identity"]["path"])==ev["identity"]["sha256"]
            assert expected=={r["group"] for r in ev["predictions"]}
            if arm=="M0":
                assert not ev["steps"]
                continue
            trace=ev["steps"]
            assert len(trace)==100 and all(len(r["groups"])==8 for r in trace)
            assert all(source[g]["split"]=="train" and source[g]["bandgap"]>0
                       for r in trace for g in r["groups"])
            budget.append([(r["groups"],r["tokens"]) for r in trace])
        assert budget[0]==budget[1]==budget[2]
    print("PASS: nine untouched frozen states, seven native conditions per grid where allowed, matched adapter exposure")


def eos(source):
    summary=load(HERE/"data/eos_difficulty.json")
    assert summary["status"]=="GO" and all(summary["checks"].values())
    counts={(r["split"],r["kind"]):r["count"] for r in load(HERE/"data/eos_legal_position_counts.json")}
    for seed in DESIGN["seeds"]:
        row=load(HERE/f"data/eos_groups_seed{seed}.json")
        assert len(row["groups"])==2141 and row["maximum_abs_difference_vs_P21_true_eos_nll"]==0
        assert sha(ROOT/row["checkpoint"]["path"])==row["checkpoint"]["sha256"]
        observed=Counter()
        with gzip.open(HERE/f"data/eos_positions_seed{seed}.jsonl.gz","rt") as fd:
            for line in fd:
                rec=json.loads(line)
                s=source[rec["group"]]
                assert rec["split"]==s["split"]
                assert 0<=rec["eos_probability"]<=1
                if rec["is_true_eos"]:
                    assert rec["t"]==len(s["words"])
                    observed[s["split"],"true_eos"]+=1
                if rec["c2_allows"]:
                    observed[s["split"],"c2_allowed"]+=1
                if rec["native_allows"]:
                    assert rec["c2_allows"]
                    observed[s["split"],"native_allowed"]+=1
        assert observed==counts
    print("PASS: true EOS positions, P18 legal flags, per-seed denominators and numerical equality to P21")


def schedules(source):
    expected={k for k,v in source.items() if v["split"]=="train"}
    schedule=load(HERE/"data/eos_curriculum_schedule.json")
    for per_seed in schedule.values():
        for epoch,members in enumerate(per_seed["batch_members"]):
            for sample_order in per_seed["order"].values():
                ids=sample_order[epoch]
                assert sorted(ids)==list(range(119))
                assert [len(members[j]) for j in ids]==[16]*118+[15]
                groups=[g for j in ids for g in members[j]]
                assert set(groups)==expected and len(groups)==len(expected)
    print("PASS: every curriculum uses identical batches, step counts, and complete exposure")


def reports():
    names=("condition_encoder_audit","rbf_residual_design","rbf_parameter_matched_comparison",
           "bandgap_local_response","eos_difficulty_analysis","node_count_control","seed_stability","decision")
    for file in [HERE/f"reports/P22_{n}.md" for n in names]+[HERE/"README.md"]:
        text=file.read_text()
        assert len(text)>500
        for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)",text):
            if "://" in link or link in ("SHA256SUMS","logs/verification.log"):
                continue
            assert (file.parent/link.split("#")[0]).exists(),(file,link)
    with (HERE/"reports/P22_experiment_summary.csv").open() as out:
        assert sum(1 for _ in csv.DictReader(out))==1271
    for path in (HERE/"configs/design.sha256",HERE/"logs/historical_lists.sha256"):
        for line in path.read_text().splitlines():
            digest,name=line.split()
            assert sha(HERE/name)==digest,name
    assert (HERE/"logs/historical_integrity_errors.log").stat().st_size==0
    assert len((HERE/"logs/historical_integrity.log").read_text().splitlines())==8
    for p in (HERE/"src").glob("*.py"):
        compile(p.read_text(),str(p),"exec")
    print("PASS: nine deliverables, internal links, preflight design and historical SHA")


if __name__=="__main__":
    source=records()
    adapters(source)
    eos(source)
    schedules(source)
    reports()
