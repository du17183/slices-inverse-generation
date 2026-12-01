"""Use the original SLI2Cry CPU OAM-S and OAM-L compiled models."""
from pathlib import Path

from structure_metrics import sha


def make_calculator(path, expected_sha, variant):
    path = Path(path).resolve(strict=True)
    if sha(path) != expected_sha:
        raise ValueError(f"NequIP weights changed: {path}")
    import torch
    from nequip.integrations.ase import NequIPCalculator

    torch.set_num_threads(1)
    calc = NequIPCalculator.from_compiled_model(
        str(path), device="cpu", chemical_species_to_atom_type_map=True,
    )
    return calc, {"weight_sha256":expected_sha, "device":"cpu", "version":f"NequIP-OAM-{variant}:0.1",
                  "source_path":str(path), "precision":"compiled TorchScript CPU native"}
