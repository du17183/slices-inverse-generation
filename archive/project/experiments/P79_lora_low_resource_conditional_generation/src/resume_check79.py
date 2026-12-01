"""Verify saved optimizer and RNG payloads without restarting a training run."""
import torch

from common79 import NEW, OUT, read, dump


def check():
    torch.set_num_threads(1)
    result={}
    for arm in NEW:
        folder=OUT/"training"/arm
        resumed=torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
        deploy=torch.load(folder/"step_2000.pt",map_location="cpu",weights_only=True)
        assert resumed["step"]==deploy["step"]==2000
        assert resumed["totals"]==deploy["totals"]
        assert resumed["model"].keys()==deploy["model"].keys()
        for key,value in deploy["model"].items():
            assert torch.equal(value,resumed["model"][key]),(arm,key)
        rngs={}
        for key in ("cpu_rng","cuda_rng"):
            state=resumed[key]
            assert state.dtype==torch.uint8 and state.ndim==1 and state.numel()>0
            rngs[key]=state.numel()
        restored=torch.Generator(device="cpu")
        restored.set_state(resumed["cpu_rng"])
        assert torch.equal(restored.get_state(),resumed["cpu_rng"])
        entries=resumed["optimizer"]["state"]
        params={i for p in resumed["optimizer"]["param_groups"] for i in p["params"]}
        manifest=read(folder/"parameters.json")
        assert entries.keys()<=params and entries
        assert len(params)==sum(v["trainable"] for v in manifest.values())
        assert all(int(data["step"])==2000 for data in entries.values())
        result[arm]=dict(step=2000,optimizer_tensors=len(params),optimizer_tensors_with_state=len(entries),
             checkpoint_bytes=(folder/"resume.pt").stat().st_size,model_tensors=len(deploy["model"]),
             rng_bytes=rngs,model_exact=True)
        print(arm,result[arm],flush=True)
    dump(OUT/"manifests/resume_payload_verification.json",result)


if __name__=="__main__":
    check()
