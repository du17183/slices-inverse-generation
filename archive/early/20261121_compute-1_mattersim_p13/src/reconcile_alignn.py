"""Use identical numeric inputs for physically identical, zero-step endpoints."""
import csv

from structure_metrics import ROOT, load
from summarize import csv_out

base_dir=ROOT/"bandgap"
with (base_dir/"alignn_comparison.csv").open() as f:
    rows=list(csv.DictReader(f))
with (base_dir/"alignn_exact_inputs.csv").open() as f:
    exact={r["formula"]:r for r in csv.DictReader(f)}
manifest=load(ROOT/"audit/source_manifest.json")["inputs"]
output=[]
for source in rows:
    r=source.copy()
    f,g=r["formula"],r["geometry"]
    normalized=exact[f]
    if normalized["status"]!="PASS":
        raise ValueError(f"Shared normalized baseline failed: {f}")
    v0=float(normalized["prediction_eV"])
    r.update(raw_cif_or_endpoint_archive_pred_eV=source.get("prediction_eV"), exact_input_anchor_eV=v0,
             prediction_policy="saved_endpoint_JSON", delta_from_same_run_input_eV=None)
    if g=="input":
        r.update(prediction_eV=v0,source=normalized["source"],source_sha256=normalized["source_sha256"],
                 prediction_policy="normalized_input_JSON")
    elif g.endswith(("_cell","_fixed")):
        arm,mode=g.rsplit("_",1)
        status=load(ROOT/"relaxation"/arm/f/mode/"result.json")
        raw_state=manifest[f]["raw_descriptor"]["state_sha256"]
        exact_same=(status["final"]["state_sha256"] == status["initial"]["state_sha256"] == raw_state)
        if exact_same:
            r.update(prediction_eV=v0,source=normalized["source"],source_sha256=normalized["source_sha256"],
                     prediction_policy="verified_identical_state")
    if r["status"]=="PASS":
        r["delta_from_same_run_input_eV"]=float(r["prediction_eV"])-v0
    output.append(r)
csv_out("bandgap/alignn_geometry_consistent.csv",output)
