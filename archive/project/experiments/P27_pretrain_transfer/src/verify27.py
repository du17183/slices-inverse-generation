"""Read-only check of the saved weights, generated requests, bounds and identities."""
import json
import subprocess
from io27 import DATA,HERE,PLAN,ROOT,digest,read,rows


def main():
    base=HERE/"runs"/str(PLAN["pilot_seed"])
    assert (HERE/"logs/gpu_exit.txt").read_text().strip()=="0"
    subprocess.run(["sha256sum","--quiet","-c","config/execution.sha256"],cwd=HERE,check=True)
    subprocess.run(["sha256sum","--quiet","-c","configs/inputs.sha256"],cwd=ROOT,check=True)
    subprocess.run(["sha256sum","--quiet","-c","configs/v4_source.sha256"],cwd=ROOT,check=True)
    params=read(DATA/"initialization_lock.json")
    assert all(digest(ROOT/r["path"])==r["sha256"] for r in params["archive_history"])
    pre=read(base/"pretrain/training.json")
    assert pre["from_sha256"]==params["weight_sha256"]
    assert pre["supervised_tokens"]==0 and pre["unsupervised_tokens"]>0
    assert digest(base/"pretrain/model.pt")==pre["weight_sha256"]
    from model27 import read_weight
    import torch
    shared=read_weight(base/"pretrain/model.pt")
    for arm in ("T2","T3"):
        state=read_weight(base/arm/"model.pt")
        allowed=set(params["arm_parameters"][arm]["names"])
        changes={k for k in state if not torch.equal(state[k],shared[k])}
        assert changes and changes<=allowed
        print(f"PASS {arm}: {len(changes)} changed tensors, every frozen tensor bitwise identical")
    track=set()
    supers={}
    batches=0
    char_count=0
    for arm in PLAN["arms"]:
        r=read(base/arm/"training.json")
        assert digest(base/arm/"model.pt")==r["weight_sha256"]
        assert r["from_sha256"]==(params["weight_sha256"] if arm.startswith("T0") else pre["weight_sha256"])
        supers[arm]=r["supervised_tokens"]
        for d in PLAN["decoders"]:
            f=base/arm/"generation"
            for i,goal in enumerate(PLAN["sampling_plan"]):
                file=f/f"{d}_{i}.jsonl"
                source=[json.loads(line) for line in file.read_text().splitlines()]
                extract=read(file.with_suffix("")/"evaluation/outcomes.json")
                assert len(source)==len(extract)==PLAN["sampling_batch"]
                assert [r_["sample_id"] for r_ in source]==[r_["sample_id"] for r_ in extract]
                for row in source:
                    assert row["sample_id"] not in track
                    assert row["condition"]["formation_energy_per_atom"]==goal
                    assert row["rng_seed"]==PLAN["sampling_base_seed"]+i
                    assert row["checkpoint_sha256"]==r["weight_sha256"]
                    assert row["model_arm"]==arm and row["arm"]==d
                    char_count+=len(row["token_ids"])
                    track.add(row["sample_id"])
                batches+=1
    assert len({supers[k] for k in PLAN["arms"] if k!="T0equal"})==1
    assert batches==40 and len(track)==560
    assert len(rows(HERE/"reports/P27_experiment_summary.csv"))==40
    assert len(list((HERE/"reports").glob("P27_*")))==10
    assert read(base/"gpu_complete.json")["wall_seconds"]<PLAN["max_pilot_gpu_seconds"]
    print(f"PASS {batches} batches, {len(track)} unique requests, {char_count} autoregressive positions")
    print("Equal supervised tokens and checkpoint identity PASS",supers)
    print("CPU reconstruction identities and all required reports PASS")
    print("Historical input and source SHA256 PASS")


if __name__=="__main__":
    main()
