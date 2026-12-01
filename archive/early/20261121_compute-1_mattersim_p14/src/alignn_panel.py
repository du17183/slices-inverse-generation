"""Frozen P13 HTS ALIGNN proxy on the same JSON representation and accepted joint outputs."""
import csv
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

import torch
from alignn.graphs import Graph
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from jarvis.core.atoms import pmg_to_atoms
from pymatgen.core import Structure

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT.parents[1]/"slices_baseline_diagnostic_20261120/runtime/assets/bandgap"
if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
    raise RuntimeError("CPU environment required")
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
weights=ASSETS/"hts_model_state_only.pt"
digest="fd7fbc2db86d0b0b5a85bd62729b8b39c4a1ed5848fc3fba26317e4ee3e67c12"
assert sha(weights)==digest
torch.set_num_threads(1)
torch.manual_seed(16092093)
model=ALIGNN(ALIGNNConfig(name="alignn",output_features=1)).eval().to("cpu")
ck=torch.load(weights,map_location="cpu",weights_only=True)
assert set(ck)=={"model"} and all(torch.is_tensor(t) for t in ck["model"].values())
model.load_state_dict(ck["model"],strict=True)


def predict(path):
    s=Structure.from_dict(json.loads(path.read_text()))
    a=pmg_to_atoms(s)
    g,lg=Graph.atom_dgl_multigraph(a,cutoff=8,max_neighbors=12)
    with torch.inference_mode():
        out=float(model([g.to("cpu"),lg.to("cpu"),torch.tensor(a.lattice_mat,device="cpu")]).reshape(-1).item())
    if not math.isfinite(out):
        raise ValueError("Nonfinite ALIGNN")
    return out


panel=json.loads((ROOT/"sampling/manifest.json").read_text())
fields=["structure_id","formula","geometry","status","prediction_eV","baseline_eV","change_eV",
        "identical_input_reused","source","source_sha256","historical_ALIGNN_eV","backend_joint_status",
        "accepted_endpoint","weight_sha256","wall_s","error","traceback"]
with (ROOT/"bandgap/alignn_predictions.csv").open("x",buffering=1) as f:
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader()
    for item in panel:
        k=item["structure_id"]
        baseline=None
        for arm in ("input","mattersim_1m","mattersim_5m"):
            row=dict(structure_id=k,formula=item["formula"],geometry=arm,status="NOT_RUN",
                    weight_sha256=digest,historical_ALIGNN_eV=item.get("terminal_bandgap_alignn_eV"))
            started=time.perf_counter()
            try:
                if arm=="input":
                    path=ROOT/"structures/original"/k/"input.json"
                    baseline=predict(path)
                    value=baseline
                else:
                    task=ROOT/"relaxation"/arm/k/"cell"
                    res=json.loads((task/"result.json").read_text())
                    row["backend_joint_status"]=res["status"]
                    row["accepted_endpoint"]=res["status"].startswith("CONVERGED")
                    path=task/"after.json"
                    if not path.is_file() and not row["accepted_endpoint"]:
                        row["status"]="NO_EXPORTED_ENDPOINT"
                        row["wall_s"]=time.perf_counter()-started
                        w.writerow(row)
                        continue
                    same=res["final"]["state_sha256"]==item["state_sha256"]
                    value=baseline if same and baseline is not None else predict(path)
                    row["identical_input_reused"]=same and baseline is not None
                    if row["identical_input_reused"]:
                        path=ROOT/"structures/original"/k/"input.json"
                row.update(status="PASS",prediction_eV=value,baseline_eV=baseline,
                           change_eV=value-baseline if baseline is not None else None,
                           source=str(path.relative_to(ROOT)),source_sha256=sha(path))
            except Exception as exc:
                row.update(status="FAIL",error=repr(exc),traceback=traceback.format_exc())
            row["wall_s"]=time.perf_counter()-started
            w.writerow(row)
        print(k,flush=True)
assert not torch.cuda.is_initialized()
