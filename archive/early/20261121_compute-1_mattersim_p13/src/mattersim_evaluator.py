"""Validated local-weight adapter around the installed MatterSim ASE API."""
import gc
import hashlib
from pathlib import Path

from structure_metrics import ROOT, load, sha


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
    name = path.stem.split("-")[-1].lower()
    contract = load(ROOT/"audit/loader_compatibility.json")[name]
    if contract["weight_sha256"] != expected_sha:
        raise ValueError("Buffer audit weight identity mismatch")
    checked = potential.model.load_state_dict(checkpoint["model"], strict=False)
    if (checked.missing_keys != contract["missing_keys"] or checked.unexpected_keys
            or set(checked.missing_keys) & set(dict(potential.model.named_parameters()))):
        raise ValueError(f"State dict keys violated the audited loader contract: {checked}")
    if checked.missing_keys:
        b = dict(potential.model.named_buffers())["sbf.coef"].detach().cpu().numpy()
        if hashlib.sha256(b.tobytes()).hexdigest() != contract["coeff_buffer_table_sha256"]:
            raise ValueError("Initialized SBF buffer bytes differ from the audited constant")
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
