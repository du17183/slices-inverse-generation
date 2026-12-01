"""Optional CPU probe with the pinned official HTS JARVIS band-gap model."""
import argparse
import csv
import hashlib
import json
import math
import os
import traceback
from collections import defaultdict
from pathlib import Path

WEIGHT_SHA = "6692dbb300a8284cfeb92dfe033e11eee899e2a6ce07cdef4c0b10663967c879"


def key(row):
    return tuple(round(float(row[name]), 8) for name in ("formation_energy_per_atom","band_gap"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--state-sha", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--decode", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("must hide CUDA")
    if hashlib.sha256(args.asset.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError("unexpected asset SHA")
    import torch
    from alignn.graphs import Graph
    from alignn.models.alignn import ALIGNN, ALIGNNConfig
    from jarvis.core.atoms import pmg_to_atoms
    from pymatgen.core import Structure

    torch.set_num_threads(1)
    torch.manual_seed(16092093)
    if hashlib.sha256(args.state.read_bytes()).hexdigest() != args.state_sha:
        raise ValueError("unexpected tensor-only projection identity")
    checkpoint = torch.load(args.state,map_location="cpu",weights_only=True)
    if set(checkpoint) != {"model"} or not all(torch.is_tensor(x) for x in checkpoint["model"].values()):
        raise ValueError("invalid tensor-only model archive")
    model = ALIGNN(ALIGNNConfig(name="alignn",output_features=1)).eval().to("cpu")
    model.load_state_dict(checkpoint["model"],strict=True)
    args.out.mkdir()
    references = defaultdict(list)
    for i,z in enumerate(json.loads((args.data / "cifs_filtered.json").read_text())):
        references[key(z)].append((i,z))
    with (args.data / "val_data.csv").open() as fh:
        validation = list(csv.DictReader(fh))
    ranked = sorted(validation, key=lambda r: hashlib.sha256(("SL-MGPT-EG-CHECK:"+r["SLICES"]).encode()).hexdigest())
    validated = [references[key(r)][0] for r in ranked if len(references[key(r)]) == 1][:32]
    graphs = {r["candidate_id"]:r for r in json.loads(args.graph.read_text())}
    raw = [json.loads(line) for line in args.decode.read_text().splitlines()]
    with (args.out / "predictions.jsonl").open("x", buffering=1) as fh:
        for kind, inputs in (("bundled_validation_cif", validated), ("generated_endpoint", sorted(raw,key=lambda r:r["candidate_id"]))):
            for item in inputs:
                row = {"scope":kind}
                if kind == "bundled_validation_cif":
                    idx, ref = item
                    row.update(candidate_id=f"VAL-{idx:04d}", target_bandgap=ref["band_gap"])
                else:
                    rid = item["candidate_id"]
                    r = graphs[rid]
                    row.update(candidate_id=rid, target_bandgap=r["target_bandgap"],target_eform=r["target_eform"],
                               decode_status=item["decode_status"])
                    if item["decode_status"] != "FULL_STRUCTURE_RETURNED":
                        row["status"] = "NO_FULL_ENDPOINT"
                        fh.write(json.dumps(row)+"\n")
                        continue
                try:
                    structure = (Structure.from_str(ref["cif"],fmt="cif") if kind=="bundled_validation_cif"
                                 else Structure.from_file(item["structures"][-1]))
                    atoms = pmg_to_atoms(structure)
                    g, lg = Graph.atom_dgl_multigraph(atoms,cutoff=8,max_neighbors=12)
                    with torch.inference_mode():
                        lat = torch.tensor(atoms.lattice_mat, device="cpu")
                        value = float(model([g.to("cpu"),lg.to("cpu"),lat]).reshape(-1).item())
                    if not math.isfinite(value):
                        raise ValueError("nonfinite model output")
                    row.update(status="PASS",prediction_eV=value,abs_error_eV=abs(value-row["target_bandgap"]))
                except Exception as exc:
                    row.update(status="FAIL",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
                fh.write(json.dumps(row,allow_nan=False)+"\n")
            print("completed",kind,len(inputs),flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("unexpected CUDA initialization")


if __name__ == "__main__":
    main()
