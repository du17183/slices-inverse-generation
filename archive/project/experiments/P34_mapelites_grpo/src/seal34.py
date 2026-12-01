"""Readback integrity of measured P34 candidates, rewards and artifacts."""
from pathlib import Path
from io34 import HERE,DATA,A,B,decode_completion,read,dump,digest

def check_records(rows):
    assert len(rows)==len({r["sample_id"] for r in rows})
    for r in rows:
        text,eos,status=decode_completion(r["token_ids"])
        assert (text or "",eos,status)==(r["slices"],r["first_eos"],r["readout_status"])
        if r["full_reconstruction"]:
            f=Path(r["evidence_dir"])/r["structure_json"]
            assert f.is_relative_to(HERE) and f.is_file() and f.with_suffix(".cif").is_file()

def main():
    map_ids={}
    reached=[]
    for p in (HERE/"runs/map").glob("*/*/rounds.json"):
        rows=[r for q in read(p) for r in q["requests"]]
        assert len(rows)==A["candidate_budget"]
        check_records(rows)
        for r in rows:
            rt=r["sample_id"]
            if rt in map_ids:
                assert r==map_ids[rt]
            else:
                map_ids[rt]=r
        reached.append(p)
    assert len(map_ids)==3*(A["candidate_budget"]+2*(A["candidate_budget"]-A["warm"]))
    assert len(reached)==9
    audit_n=0
    for mode in ("C0","C2"):
        raw=read(HERE/f"runs/reward_audit/{mode}/outcomes.json")
        check_records(raw)
        assert len(raw)==B["audit_groups"]*B["audit_group_size"]
        audit_n+=len(raw)
    ga=read(DATA/"fresh_reward_gate.json")
    grpo=DATA/"grpo_pilot_receipt.json"
    training=eval_n=0
    if grpo.exists():
        p=read(grpo)
        base=HERE/"runs/grpo"
        for z in (base/"rollouts").glob("*/all_groups.json"):
            r=[j for group in read(z) for j in group["outcomes"]]
            check_records(r)
            training+=len(r)
        assert training==B["rollout_rounds"]*B["groups_each_round"]*B["train_group"]
        for label,sha in p["truth"].items():
            if label!="R0":
                assert digest(base/label/"model.pt")==sha
            for d in ("C0","C2"):
                rr=read(base/label/"evaluation"/f"{d}_outcomes.json")
                check_records(rr)
                eval_n+=len(rr)
        assert eval_n==8*B["eval_per_decoder"]
        assert (HERE/"logs/grpo_resource.log").read_text().rstrip().endswith("GPU release snapshot")
        assert (HERE/"logs/grpo_eval_only_resource.log").read_text().rstrip().endswith("GPU release snapshot")
    assert len(list((HERE/"reports").glob("P34_*")))==15
    assert (HERE/"logs/map_audit_resource.log").read_text().rstrip().endswith("GPU release snapshot")
    dump(DATA/"integrity.json",dict(passed=True,measured_map_candidates=len(map_ids),
        audited_reward_requests=audit_n,grpo_requested=training,grpo_evaluated=eval_n,
        grpo_reward_gate=ga["passed"],delivered_reports=15))
    print("P34 full artifact readback PASS")

if __name__=="__main__":
    main()
