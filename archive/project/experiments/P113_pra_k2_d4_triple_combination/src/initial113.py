"""Verify the actual P93 step zero tensors for matched model factors."""
import torch

from core113 import *


def main():
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    archive={}
    for line in (P93/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        if name.endswith("/step_0.pt") or name.endswith("/configs/protocol.json"):
            archive[name]=digest
    result=[]
    lock=read(M/"experiment_lock.json")
    for seed in SEEDS:
        ckpts={}
        config=f"runs/{seed}/configs/protocol.json"
        check(P93/config,archive[config])
        for arm in ARMS:
            name=f"runs/{seed}/training/{arm}/step_0.pt"
            check(P93/name,archive[name])
            obj=torch.load(P93/name,map_location="cpu",weights_only=True)
            assert (obj["seed"],obj["arm"],obj["step"],obj["source_sha256"])==(
                seed,arm,0,lock["training"][str(seed)]["identity"]["start_sha256"])
            ckpts[arm]=obj["model"]
        trunk=ckpts["MLE"]
        assert all(k.startswith("base.") for k in trunk)
        shared=[k for k in trunk if isinstance(trunk[k],torch.Tensor)]
        assert all(torch.equal(v,ckpts[a][k]) for k in shared for v in (trunk[k],) for a in ARMS[1:])
        pointer={k for k in ckpts["PRA"] if k.startswith("base.structure.")}
        auxiliary={k for k in ckpts["K2"] if k.startswith("extra.")}
        assert pointer and auxiliary
        assert all(torch.equal(ckpts["PRA"][k],ckpts["PRA-K2"][k]) for k in pointer)
        assert all(torch.equal(ckpts["K2"][k],ckpts["PRA-K2"][k]) for k in auxiliary)
        result.append(dict(seed=seed,shared_trunk_tensor_n=len(shared),matched_pointer_tensors=len(pointer),
               matched_auxiliary_tensors=len(auxiliary),shared_trunk_parameters=sum(trunk[k].numel() for k in shared),
               checkpoint_hashes={arm:archive[f"runs/{seed}/training/{arm}/step_0.pt"] for arm in ARMS}))
        print(result[-1],flush=True)
    assert not torch.cuda.is_initialized()
    save(M/"historical_initialization_check.json",dict(status="PASS",seeds=result))


if __name__=="__main__":
    main()
