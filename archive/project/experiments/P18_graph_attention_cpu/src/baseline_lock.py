"""Audit the original and equal-budget continued model families without forward."""
import json
import os

import torch

from common import HERE,P14,dump,vocab


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    P17=P14/"experiments/P17_cross_attention"
    plan=json.loads((P17/"configs/design.json").read_text())
    phases=[]
    for task in ("eform","bandgap","joint"):
        for seed in (42,43,44):
            origin=P14/f"experiments/baseline_{task}_seed{seed}"
            receipt=json.loads((origin/"provenance.json").read_text())
            config=json.loads((origin/"config.yaml").read_text())["params"]
            continued=P17/f"runs/{task}/{seed}/M1"
            r=json.loads((continued/"training.json").read_text())
            c=json.loads((continued/"config.json").read_text())
            assert c["base_weight_sha"]==receipt["weight_sha256"]
            assert c["base_split_sha"]==receipt["split_manifest_sha256"]
            assert c["settings"]==plan and r["steps"]==plan["updates"]==500 and r["passed"]
            a=torch.load(origin/"baseline.pt",map_location="meta",weights_only=True)
            b=torch.load(continued/"model.pt",map_location="meta",weights_only=True)
            assert a.keys()==b.keys() and all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype for k in a)
            phases.append(dict(task=task,seed=seed,M0=str((origin/"baseline.pt").relative_to(P14)),
                M0_sha=receipt["weight_sha256"],M1=str((continued/"model.pt").relative_to(P14)),M1_sha=r["weight_sha"],
                config=config,same_tensor_schema=True,updates=r["steps"],state_entries=len(a)))
    assert not torch.cuda.is_initialized()
    dump("data/baseline_identity.json",dict(models=phases,train_plan=plan,vocab_size=len(vocab())))
    print("PASS: 9 native checkpoint pairs and equal-budget tensor schema",flush=True)


if __name__=="__main__":
    main()
