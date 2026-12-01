"""Validate P36 identities, supervision and requested deliverables."""
import ast
import re
import numpy as np

from common36 import HERE,DATA,RUN,ROOT,P26,P27,P17,PLAN,read,dump,digest,VOCAB
from common36 import csv_out

def main():
    d=read(DATA/"decision.json")
    identity=read(DATA/"identities.json")
    p=read(DATA/"teacher_distribution_receipt.json")
    assert p["passed"]
    assert len(read(DATA/"teacher_candidate_manifest.json"))==PLAN["teacher_conditions"]*PLAN["samples_per_condition"]
    c2=ROOT/"p15_20261122/src/constraints.py"
    eos=ROOT/"experiments/P28_fudge_mbr/src/readout28.py"
    for s,x in identity.items():
        assert digest(ROOT/x["checkpoint"])==x["sha256"]
        assert digest(c2)==x["C2_sha"] and digest(eos)==x["eos_sha"]
    locked=read(DATA/"training_schedule_lock.json")
    assert digest(DATA/"schedules.json")==locked["schedule_sha"]
    assert digest(DATA/"teacher_candidate_manifest.json")==locked["source_sha"]
    files=[
        *(ROOT/x["checkpoint"] for x in identity.values()),
        c2,eos,
        *(P27/"data_manifest"/f"A_{s}.csv" for s in ("train","val","test")),
        P26/"reports/P26_dataset_A_manifest.csv",
        HERE.parent/"P35_factorized_structured_head"/"data/val.jsonl.gz",
        ROOT/"experiments/P33_exact_speculative_decoding/src/cache33.py",
        ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
        ROOT/"experiments/P30_constrained_curriculum/src/pipeline30.py",
        ROOT/"experiments/P17_cross_attention/src/structure_eval.py",
        ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py",
        ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py",
        ROOT/"scripts/evaluate.py",
        ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json",
        *sorted((ROOT/"runtime/cache/slices_nequip").glob("*.pth")),
    ]
    csv_out(DATA/"source_SHA256.csv",[dict(project_relative_path=str(r.relative_to(ROOT)),bytes=r.stat().st_size,
                                        sha256=digest(r)) for r in files])
    arms,totals={},set()
    req=read(DATA/"validation_requests.json")
    expected={r["candidate_id"]:r["condition_id"] for r in req}
    for a in ["K0","K1","K2","K3","K4"]:
        folder=RUN/"pilot"/a
        if a!="K0":
            r=read(folder/"training.json")
            assert r["initial"]==identity[str(PLAN["model_seed"])]["sha256"]
            assert digest(HERE/r["snapshots"][str(PLAN["updates"])]["path"])==r["snapshots"][str(PLAN["updates"])]["sha"]
            assert r["tokens"]==locked["arm_stats"][a]["tokens"]
            assert r["updates"]==PLAN["updates"]
            totals.add((r["tokens"],r["updates"]))
        for label in ("real","teacher"):
            path=folder/"fixed"/f"{label}_prefix_diagnostic.npz"
            with np.load(path,allow_pickle=False) as npz:
                tp=npz["teacher_prob"];sp=npz["student_C2_prob"];un=npz["student_C0_prob"]
                assert tp.shape==sp.shape==un.shape==(len(npz["y"]),len(VOCAB))
                for prob in (tp,sp,un):
                    assert np.isfinite(prob).all() and (prob>=0).all()
                    assert np.allclose(prob.sum(-1),1.,atol=2e-6,rtol=0)
                assert np.count_nonzero(sp[tp==0])==0
                assert np.allclose((un*(tp==0)).sum(-1),npz["illegal_prob"],atol=2e-6,rtol=0)
        for mode in ("C0","C2"):
            out=folder/"fixed"/mode
            rows=read(out/"outcomes.json")
            assert len(rows)==len(req)==len({r["sample_id"] for r in rows})
            assert {r["candidate_id"]:r["condition_id"] for r in rows}==expected
            for r in rows:
                if r["full_reconstruction"]:
                    assert (HERE/r["evidence_dir"]/r["structure_json"]).exists()
            arms[a,mode]=len(rows)
    assert len(totals)==1 and digest(HERE/"config/design.json")==read(DATA/"cpu_contract.json")["design_sha"]
    prereg=(HERE/"config/user_protocol.md").read_text()
    required=set(re.findall(r"reports/P36_[A-Za-z0-9_]+\.(?:md|csv)",prereg))
    assert len(required)==14
    for report in required:
        assert (HERE/report).stat().st_size>0,report
    for path in (HERE/"src").glob("*.py"):
        ast.parse(path.read_text(),str(path))
    for path in [HERE/"README.md",*sorted((HERE/"reports").glob("*.md")),HERE/"figures/README.md"]:
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            if not link.startswith(("https://","http://","#")):
                destination=path.parent/link.split("#")[0]
                produced_after_check={DATA/"artifact_validation.json",HERE/"SHA256SUMS"}
                if destination not in produced_after_check:
                    assert destination.exists(),(path,link)
    dump(DATA/"artifact_validation.json",dict(required_reports=len(required),fixed_cohorts=len(arms),
         validated_requests=sum(arms.values()),equal_supervised_tokens=next(iter(totals))[0],
         teacher_seed=PLAN["model_seed"],checked_checkpoint_sha=3,decision=d["decision"]))
    print(f"Verified {len(required)} reports, {sum(arms.values())} evaluation requests, {len(files)} input hashes.")


if __name__=="__main__":
    main()
