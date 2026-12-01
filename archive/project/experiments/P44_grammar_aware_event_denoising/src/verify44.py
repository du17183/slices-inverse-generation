"""Validate persisted run identity, endpoint completeness, and preserved source locks."""
import json
import os
from pathlib import Path
import subprocess

from data44 import *
from readout28 import decode_completion


def main():
    for file in ("config/prereg.sha256","config/execution.sha256","config/evaluation.sha256"):
        subprocess.run(["sha256sum","--quiet","-c",file],cwd=HERE,check=True)
    old=data(D/"source_lock.json")
    for path,digest in old.items():
        assert sha(ROOT/path)==digest,path
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=P43,check=True)
    for name in ("event_manifest.csv","event_vocabulary.json","corruption_manifest.csv"):
        assert sha(D/"input_manifests"/name)==sha(P43/"manifests"/name)
    assert sha(D/"input_manifests/tokenizer_vocabulary.json")==old["experiments/baseline_eform_seed42/vocab.json"]
    assert sha(D/"input_manifests/frozen_decoder_config.json")==old["experiments/P16_constraint_validation/configs/design.json"]
    roles=data(D/"evaluation_roster.json")
    ids={r["request_id"]:(r["condition"],r["target_system"],r["sampling_seed"],r["crystal_group"]) for r in roles}
    gpu=data(D/"gpu_receipt.json")
    assert gpu["status"]=="PASS" and gpu["conservative_cumulative_gpu_hours"]<=PLAN["held_seconds_cap"]/3600
    uuid=gpu["card"]["uuid"]
    finished={r["pid"] for r in gpu["exit_snapshot"]["processes"] if r["uuid"]==uuid}
    training_pids={data(HERE/"runs"/a/"train_complete.json")["pid"] for a in ARMS}
    assert training_pids.isdisjoint(finished)
    n=0
    held=[]
    for arm in ARMS:
        base=HERE/"runs"/arm
        for phase in ("pretrain","conditional"):
            trained=data(base/phase/"training.json")
            assert trained["model_sha"]==sha(base/phase/"model.pt")
            assert trained["optimizer_sha"]==sha(base/phase/"optimizer.pt")
            assert trained["start_weight_sha"]==INIT_LOCK["weight_sha256"]
            held.append(trained["model_sha"])
        for mode in ("C0","C2"):
            folder=base/mode
            raw=data(folder/"raw.json")
            endpoints=data(folder/"endpoints.json")
            assert len(raw)==len(endpoints)==128
            assert set(ids)=={r["request_id"] for r in raw}=={r["request_id"] for r in endpoints}
            for row in raw:
                identity=ids[row["request_id"]]
                assert identity==(row["condition"],row["target_system"],row["rng_seed"],row["crystal_group"])
                text,eos,status=decode_completion(row["raw_token_ids"])
                assert (text or "",eos,status)==(row["slices"],row["first_eos"],row["readout_status"])
            for r in endpoints:
                if r.get("structure_json"):
                    fn=Path(r["evidence_dir"])/r["structure_json"]
                    assert fn.is_relative_to(folder) and fn.is_file() and fn.with_suffix(".cif").is_file()
                if r["testing_match"]:
                    assert not r["eligible"] and not r["unique_rep"]
            n+=len(endpoints)
    keys=("n","input_tokens","target_tokens","padding_tokens","effective_supervised_tokens")
    matched_steps=0
    for phase in ("pretrain","conditional"):
        for epoch in (1,2,3):
            counts=[]
            for arm in ARMS:
                with (HERE/"runs"/arm/phase/f"epoch_{epoch}.jsonl").open() as f:
                    rows=[json.loads(line) for line in f]
                counts.append([tuple(r[k] for k in keys) for r in rows])
            assert counts[0]==counts[1]==counts[2]
            matched_steps+=len(counts[0])
    assert matched_steps==2208
    assert len(set(held))==6
    assert n==768
    assert len(list((HERE/"reports").glob("P44_*")))==13
    dump(D/"verification.json",dict(status="PASS",training_seed=SEED,raw_requests=n,archived_models=len(held),
         reports=13,matched_training_steps_per_arm=matched_steps,gpu_uuid=uuid,gpu_processes_remaining_at_finish=len(finished),source_files=len(old)))
    print("All P44 sources, models, optimizers, 768 requests, reports and first-EOS receipts verified.",flush=True)

if __name__=="__main__":
    main()
