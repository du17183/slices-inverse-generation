"""Evaluate frozen formation-energy and band-gap proxies on CPU."""
import json
import math
import os
from pathlib import Path
import sys
import time

from pymatgen.core import Structure
import torch

ROOT = Path(__file__).resolve().parents[1]
P14 = ROOT.parent.parent
sys.path.insert(0, str(P14 / "scripts"))
from property_proxy import get_gap

PLAN = json.loads((ROOT/"configs/design.json").read_text())
BOUNDS = json.loads((P14/"configs/development.json").read_text())["property_bounds"]


def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    estimator = get_gap()
    pending = [(block["id"],arm) for block in PLAN["blocks"] for arm in PLAN["arms"]]
    while pending:
        available = 0
        for block, arm in tuple(pending):
            root = ROOT / "runs" / block / arm / "evaluation"
            if not (root / "outcomes.json").is_file():
                continue
            with (root/"proxy_results.partial").open("x") as f:
                for row in json.loads((root/"outcomes.json").read_text()):
                    started = time.monotonic()
                    eligible = row["reasonable"]
                    result = dict(sample_id=row["sample_id"], values={}, errors={}, status="NO_ENDPOINT", hit=False)
                    if row["full_reconstruction"]:
                        errors = {}
                        value = row.get("eform_proxy")
                        if value is not None and math.isfinite(value):
                            result["values"]["formation_energy_per_atom"] = value
                        else:
                            errors["formation_energy_per_atom"] = "missing or nonfinite frozen energy estimate"
                        try:
                            s = Structure.from_dict(json.loads((root/row["structure_json"]).read_text()))
                            value = estimator(s)
                            if not math.isfinite(value):
                                raise ValueError("nonfinite HTS band gap")
                            result["values"]["band_gap"] = value
                        except Exception as exc:
                            errors["band_gap"] = repr(exc)
                        result["status"] = "PROXY_FAILURE" if errors else "PASS"
                        result["errors"] = errors
                        if set(row["condition"]) <= set(result["values"]):
                            result["absolute_errors"] = {k:abs(result["values"][k]-v) for k,v in row["condition"].items()}
                            result["property_window_hit"] = all(v<=BOUNDS[k] for k,v in result["absolute_errors"].items())
                            result["hit"] = eligible and result["property_window_hit"]
                    result["wall_s"] = time.monotonic()-started
                    f.write(json.dumps(result,allow_nan=False)+"\n")
            (root/"proxy_results.partial").rename(root/"proxy_results.jsonl")
            pending.remove((block,arm))
            available += 1
        if pending and not available:
            status = ROOT / "logs/reconstruction_status.txt"
            if status.is_file() and status.read_text().strip() != "0":
                raise RuntimeError("CPU reconstruction stopped before completion")
            time.sleep(2)
    assert not torch.cuda.is_initialized()
    print("All 162 block/arm proxy tables complete",flush=True)


if __name__ == "__main__":
    run()
