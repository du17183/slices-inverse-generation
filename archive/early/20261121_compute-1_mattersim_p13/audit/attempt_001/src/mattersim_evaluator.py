"""Validated local-weight adapter around the installed MatterSim ASE API."""
import gc
from pathlib import Path

from structure_metrics import sha


def make_calculator(path, expected_sha, device):
    path = Path(path).absolute()
    if sha(path) != expected_sha:
        raise ValueError(f"Weight SHA mismatch: {path}")
    import torch
    from mattersim.forcefield.potential import MatterSimCalculator, Potential

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(1313)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["model_name"] != "m3gnet":
        raise ValueError("Wrong checkpoint model")
    potential = Potential.from_checkpoint(str(path), device=device, load_training_state=False)
    checked = potential.model.load_state_dict(checkpoint["model"], strict=True)
    potential.model.eval()
    parameters = tuple(potential.model.parameters())
    if not all(p.dtype == torch.float32 and p.device == torch.device(device) for p in parameters):
        raise ValueError("Unexpected model dtype or device")
    calc = MatterSimCalculator(potential=potential, compute_stress=True, device=device,
                                args_dict={"num_workers": 0})
    identity = {"version": "MatterSim-v1.0.0", "device":device, "source_path":str(path),
                "weight_sha256":expected_sha, "parameters":sum(p.numel() for p in parameters),
                "args":checkpoint["model_args"], "precision":"float32", "tf32":False,
                "missing_keys":list(checked.missing_keys), "unexpected_keys":list(checked.unexpected_keys)}
    return calc, identity


def release_cuda():
    import torch
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
