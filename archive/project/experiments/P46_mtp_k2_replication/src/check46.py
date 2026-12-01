"""Verify immutable sources, equal exposure, request pairing, archival output and release."""
import json
import subprocess

from data45 import EOS
from study46 import DATA, HERE, P45, PLAN, ROOT, START_SHA, data, dump, runpath, sha


def verify():
    for lock in ("prereg","execution","train_entry","generate_entry","report_logic","resume_entry","cpu_resume","cpu_watchdog"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{lock}.sha256"],cwd=HERE,check=True)
    subprocess.run(["sha256sum","--quiet","-c","data/structure_backend.sha256"],cwd=HERE,check=True)
    for path,digest in data(DATA/"source_lock.json").items():
        assert sha(ROOT/path)==digest,path
    assert sha(P45/"SHA256SUMS")=="9c380b3c99cc162404ce7c3329541921911c846b87065c805691c732a989de71"
    cap=data(DATA/"gpu_generate_receipt.json")
    assert cap["status"]=="PASS" and cap["total_s"]<=PLAN["gpu_cap_s"]
    assert data(DATA/"gpu_train_receipt.json")["status"]=="PASS"
    assert not cap["claimed_card_current_pids"]
    final_card=next(x for x in cap["exit_snapshot"]["cards"] if x["uuid"]==cap["card"]["uuid"])
    assert final_card["used_mib"]<=1,final_card
    assert data(DATA/"cpu_receipt.json")["status"]=="PASS"
    r=data(DATA/"roster.json")
    summary=dict(train_runs=0,main_requests=0,approx_equal_clock_requests=0,timing_requests=0,model_files=0,
                 optimizer_files=0,test_excluded=0,accepted_geom_paths=0)
    arms=[*PLAN["arms"],PLAN["auxiliary_arm"]]
    for seed in PLAN["seeds"]:
        prior=[]
        baseline=None
        for arm in ("M1","M2","M3"):
            root=runpath(seed,arm)
            rec=data(root/"receipt.json")
            assert rec["init_sha"]==START_SHA and rec["train_rng"] and rec["updates"]==PLAN["updates"]
            source=data(DATA/"design_manifest.json")["schedules"][str(seed)]
            assert rec["data_order_sha"]==source["sha"]
            if baseline is None:
                baseline=rec["validation"]["0"]["nll"]
            assert abs(rec["validation"]["0"]["nll"]-baseline)<=1e-6
            with (root/"updates.jsonl").open() as f:
                log=[json.loads(x) for x in f]
            expected=[(x["input_tokens"],x["next_labels"],x["padded_input_tokens"]) for x in log]
            if prior:
                assert expected==prior
            prior=expected
            assert all(x["future_labels"]==x["next_labels"]-PLAN["batch"] for x in log) if arm=="M3" else all(not x["future_labels"] for x in log)
            for p in root.glob("step_*"):
                if (p/"identities.json").exists():
                    keys=data(p/"identities.json")
                    assert sha(p/"model.pt")==keys["model_sha"]
                    assert sha(p/"optimizer.pt")==keys["optimizer_sha"]
                    summary["model_files"]+=1
                    summary["optimizer_files"]+=1
            summary["train_runs"]+=1
        roster=r[str(seed)]
        for a in arms:
            for d in ("C0","C2"):
                where=runpath(seed,a)/d
                rows=data(where/"outcomes.json")
                assert len(rows)==len(roster)==PLAN["gen_count"]
                assert not data(where/"decode_timing.json")["future_heads_called"]
                for sample,req in zip(rows,roster,strict=True):
                    assert all(sample[k]==req[k] for k in ("request_id","candidate_id","target_system","condition"))
                    assert sample["rng_seed"]==req["rng"] and len(sample["token_ids"])==415
                    assert sample["train_seed"]==(None if a=="M0" else seed)
                    ix=sample["token_ids"].index(EOS) if EOS in sample["token_ids"] else None
                    assert sample["first_eos"]==ix
                    if sample.get("structure_json"):
                        file=where/"reconstruction"/sample["structure_json"]
                        assert file.is_file() and file.with_suffix(".cif").is_file()
                        summary["accepted_geom_paths"]+=1
                    if sample["test_match"]:
                        assert not sample["eligible"]
                        summary["test_excluded"]+=1
                summary["approx_equal_clock_requests" if a=="M3T" else "main_requests"]+=len(rows)
    for rnd in (1,2,3):
        for a in PLAN["arms"]:
            for d in ("C0","C2"):
                where=runpath(42,a,rnd)/d
                records=data(where/"raw.json")
                ref=data(runpath(42,a)/d/"raw.json")
                assert len(records)==PLAN["timing_requests"] and data(where/"eval_done.json")["round_id"]==rnd
                assert all(x["token_ids"]==y["token_ids"] for x,y in zip(records,ref[:len(records)],strict=True))
                summary["timing_requests"]+=len(records)
    assert (summary["train_runs"],summary["main_requests"],summary["approx_equal_clock_requests"],summary["timing_requests"])==(9,12000,3000,2400)
    assert len(list((HERE/"reports").glob("P46_*")))==14
    dump(DATA/"verification.json",dict(status="PASS",**summary,gpu_end=final_card,
            historical_sources=len(data(DATA/"source_lock.json"))))
    print(summary,flush=True)


if __name__=="__main__":
    verify()
