"""Audit frozen sources, generated request pairing, archives, and required documents."""
import ast
import csv
import re

import numpy as np
from common37 import HERE,DATA,RUN,ROOT,P36,P27,PLAN,EOS,WINDOW,read,dump,digest,csv_out
from readout28 import decode_completion


def main():
    d=read(DATA/"decision.json")
    source=read(DATA/"model_and_data_lock.json")
    for seed in (42,43,44):
        x=source[str(seed)]
        assert digest(ROOT/x["checkpoint"])==x["sha256"]
    assert digest(RUN/"teacher/model.pt")==source["42"]["sha256"]
    for a in ("K1","K2","K3","K4"):
        r=read(RUN/a/"training.json")
        assert r["model_sha"]==digest(RUN/a/"model.pt")
        assert r["initial_sha"]==source["42"]["sha256"]
        assert r["tokens"]==read(DATA/"matching_receipt.json")["stats"][a]["tokens"]
        assert r["updates"]==200
    assert len({read(RUN/a/"training.json")["tokens"] for a in ("K1","K2","K3","K4")})==1
    assert read(DATA/"online_tape_audit.json")["passed"]
    expectations={r["sample_id"]:(r["candidate_id"],r["condition_id"],r["condition"],r["target_system"])
                  for r in read(DATA/"eval_requests.json")}
    file_lock=[
        *(ROOT/source[str(s)]["checkpoint"] for s in (42,43,44)),
        *(P27/"data_manifest"/f"A_{s}.csv" for s in ("train","val","test")),
        P36/"data/teacher_candidate_manifest.json",
        ROOT/"p15_20261122/src/constraints.py",
        ROOT/"experiments/P28_fudge_mbr/src/readout28.py",
        ROOT/"experiments/P33_exact_speculative_decoding/src/cache33.py",
        ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
        ROOT/"experiments/P30_constrained_curriculum/src/pipeline30.py",
        ROOT/"scripts/evaluate.py",
    ]
    csv_out(DATA/"source_SHA256.csv",[dict(path=str(f.relative_to(ROOT)),sha256=digest(f),bytes=f.stat().st_size)
                                     for f in file_lock])
    expected_seeds=None
    checked=0
    for arm in ("K0","K1","K2","K3","K4"):
        for mode in ("C0","C2"):
            root=RUN/"evaluation"/arm/mode
            records=read(root/"outcomes.json")
            assert len(records)==len(expectations)==128
            batch_seeds=[v["sampling_seed"] for v in read(root/"generation.json")["batch_clock"]]
            if expected_seeds is None:
                expected_seeds=batch_seeds
            assert expected_seeds==batch_seeds
            tape_seen={}
            for r in records:
                key=r["request_id"]
                assert (r["candidate_id"],r["condition_id"],r["condition"],r["target_system"])==expectations[key]
                raw=r["raw_generated_ids"]
                assert EOS not in raw[:-1]
                assert (r["slices"],r["first_eos"],r["readout_status"])==(
                         lambda x:(x[0] or "",x[1],x[2]))(decode_completion(r["token_ids"]))
                tape=r["tape"]
                if tape not in tape_seen:
                    path=root/tape
                    assert r["tape_sha"]==digest(path)
                    with np.load(path,allow_pickle=False) as a:
                        assert np.allclose(a["q"].sum(-1),1,atol=2e-6,rtol=0)
                        assert not a["q"][~a["legal"]].any()
                        assert np.isfinite(a["student_logits"]).all() and np.isfinite(a["teacher_logits"]).all()
                        tape_seen[tape]=a["sampled_ids"].copy()
                i=r["offset"]
                n=r["teacher_positions"]
                assert tape_seen[tape][i:i+n].tolist()==raw[:n]
                if r["first_violation"]:
                    assert mode=="C0" and r["first_violation"]["position"]==n-1
                if r["full_reconstruction"]:
                    assert (HERE/r["evidence_dir"]/r["structure_json"]).exists()
                checked+=1
    assert checked==1280
    protocol=(HERE/"config/user_protocol.md").read_text()
    required=set(re.findall(r"reports/P37_[A-Za-z0-9_]+\.(?:md|csv)",protocol))
    assert len(required)==15
    for f in required:
        assert (HERE/f).stat().st_size>0,f
    for f in (HERE/"src").glob("*.py"):
        ast.parse(f.read_text(),str(f))
    for f in [HERE/"README.md",*sorted((HERE/"reports").glob("*.md"))]:
        for link in re.findall(r"\]\(([^)]+)\)",f.read_text()):
            if not link.startswith(("#","http://","https://")):
                ref=(f.parent/link.split("#")[0]).resolve()
                if ref not in {HERE/"SHA256SUMS",DATA/"artifact_validation.json"}:
                    assert ref.exists(),(f,link)
    dump(DATA/"artifact_validation.json",dict(reports=len(required),verified_endpoints=checked,
        matched_token_updates=True,verified_input_files=len(file_lock),decision=d["decision"]))
    print(f"Verified {len(required)} reports, {checked} independent evaluation requests, {len(file_lock)} input files.")


if __name__=="__main__":
    main()
