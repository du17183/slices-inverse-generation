"""Same historical HTS ALIGNN graph and official tensor-only CPU weights."""
import csv
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from alignn.graphs import Graph
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from jarvis.core.atoms import pmg_to_atoms
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT.parents[1] / "slices_baseline_diagnostic_20261120/runtime/assets/bandgap"
ARCHIVE_SHA = "6692dbb300a8284cfeb92dfe033e11eee899e2a6ce07cdef4c0b10663967c879"
STATE_SHA = "fd7fbc2db86d0b0b5a85bd62729b8b39c4a1ed5848fc3fba26317e4ee3e67c12"

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU ALIGNN run only")
for path, digest in [(BUNDLE/"jv_optb88vdw_bandgap_alignn.zip",ARCHIVE_SHA),(BUNDLE/"hts_model_state_only.pt",STATE_SHA)]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"ALIGNN asset mismatch {path}")
torch.set_num_threads(1)
torch.manual_seed(16092093)
checkpoint = torch.load(BUNDLE/"hts_model_state_only.pt",map_location="cpu",weights_only=True)
if set(checkpoint)!= {"model"} or not all(torch.is_tensor(v) for v in checkpoint["model"].values()):
    raise RuntimeError("Wrong tensor-only state")
model=ALIGNN(ALIGNNConfig(name="alignn",output_features=1)).eval().to("cpu")
model.load_state_dict(checkpoint["model"],strict=True)
inputs=json.loads((ROOT/"audit/source_manifest.json").read_text())["inputs"]
rows=[]
exact_inputs_only = sys.argv[1:] == ["--normalized-inputs-only"]
for f,r in inputs.items():
    paths={"input":ROOT/"structures"/f/"input.cif"}
    if r["dft_final_exists"]:
        paths["pbe_final"]=ROOT/"structures"/f/"pbe_final.json"
    for arm in ("1m","5m","nequip_s"):
        for mode in ("fixed","cell"):
            case=ROOT/"relaxation"/arm/f/mode
            p=case/"result.json"
            if p.exists() and json.loads(p.read_text())["status"].startswith("CONVERGED"):
                paths[f"{arm}_{mode}"]=case/"after.json"
    if exact_inputs_only:
        paths = {"input_exact":ROOT/"structures"/f/"normalized.json"}
    original=None
    for label,p in paths.items():
        b=dict(formula=f,geometry=label,source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
               historical_ALIGNN_input_eV=r.get("historical",{}).get("terminal_bandgap_alignn_eV"),
               pbe_indirect_eV=r.get("pbe_indirect_gap_eV"),model_state_sha256=STATE_SHA)
        start=time.perf_counter()
        try:
            s=Structure.from_dict(json.loads(p.read_text())) if p.suffix==".json" else Structure.from_file(p)
            a=pmg_to_atoms(s)
            g,lg=Graph.atom_dgl_multigraph(a,cutoff=8,max_neighbors=12)
            with torch.inference_mode():
                lat=torch.tensor(a.lattice_mat,device="cpu")
                val=float(model([g.to("cpu"),lg.to("cpu"),lat]).reshape(-1).item())
            if not math.isfinite(val):
                raise ValueError("Nonfinite prediction")
            if label=="input":
                original=val
            b.update(status="PASS",prediction_eV=val,delta_from_same_run_input_eV=val-original if original is not None else None)
            if label=="input" and b["historical_ALIGNN_input_eV"] not in ("", None):
                b["historical_replay_abs_delta_eV"]=abs(val-float(b["historical_ALIGNN_input_eV"]))
        except Exception as exc:
            b.update(status="FAIL",error=repr(exc),traceback=traceback.format_exc())
        b["wall_s"]=time.perf_counter()-start
        rows.append(b)
if torch.cuda.is_initialized():
    raise RuntimeError("Unexpected CUDA initialization")
output_name = "alignn_exact_inputs.csv" if exact_inputs_only else "alignn_comparison.csv"
with (ROOT/"bandgap"/output_name).open("x") as file:
    fields=list(dict.fromkeys(k for row in rows for k in row))
    writer=csv.DictWriter(file,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
