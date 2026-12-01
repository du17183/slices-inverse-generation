"""Apply the fixed public-generation property proxies and measure their error on held-out CIFs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from pymatgen.core import Structure

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/"configs/development.json").read_text())


def get_gap():
    from alignn.graphs import Graph
    from alignn.models.alignn import ALIGNN, ALIGNNConfig
    from jarvis.core.atoms import pmg_to_atoms
    torch.manual_seed(16092093)
    w=ROOT/"checkpoints/hts_model_state_only.pt"
    sha=hashlib.sha256(w.read_bytes()).hexdigest()
    assert sha==(ROOT/"configs/bandgap_weight.sha256").read_text().split()[0]
    net=ALIGNN(ALIGNNConfig(name="alignn",output_features=1)).eval().to("cpu")
    net.load_state_dict(torch.load(w,map_location="cpu",weights_only=True)["model"],strict=True)

    def run(s):
        j=pmg_to_atoms(s)
        g, line=Graph.atom_dgl_multigraph(j,cutoff=8,max_neighbors=12)
        with torch.inference_mode():
            return float(net([g,line,torch.tensor(j.lattice_mat,device="cpu")]).item())
    return run


def get_eform():
    from slices.relax_backends import _load_calculator
    from pymatgen.io.ase import AseAtomsAdaptor
    w=next((ROOT/"runtime/cache/slices_nequip").glob("NequIP-OAM-L-*.pth"))
    calc=_load_calculator(str(w),"cpu")
    ref=json.loads((ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json").read_text())
    def run(s):
        a=AseAtomsAdaptor.get_atoms(s)
        a.calc=calc
        e=a.get_potential_energy()
        return float((e-sum(ref[x]*n for x,n in s.composition.get_el_amt_dict().items()))/len(a))
    return run


def generate_cases(run, mode):
    if run is None:
        ref=list(csv.DictReader((ROOT/"data/metadata/structure_groups.csv").open()))
        cifs=json.loads((ROOT/"data/raw/cifs_filtered.json").read_text())
        label=list(csv.DictReader((ROOT/"data/splits/test.csv").open()))
        for r in ref:
            if r["split"]=="test":
                j=int(r["row"])
                yield dict(id=j,reference=float(label[j][mode]),cif=cifs[int(r["source_cif_index"])]["cif"])
    else:
        e=(run/"evaluation").resolve()
        for r in json.loads((e/"outcomes.json").read_text()):
            yield dict(id=r["candidate_id"],reference=r["condition"].get(mode),reasonable=r["reasonable"],
                       state_path=str(e/r["structure_json"]) if r.get("structure_json") else None,
                       cached=r.get("eform_proxy") if mode=="formation_energy_per_atom" else None)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("band_gap","formation_energy_per_atom"))
    p.add_argument("--run",type=Path)
    a=p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    torch.set_num_threads(1)
    proxy=get_gap() if a.mode=="band_gap" else (get_eform() if not a.run else None)
    dst=(a.run/"evaluation" if a.run else ROOT/"data/metadata")/f"proxy_{a.mode}"
    summary=dict(mode=a.mode,source="generated" if a.run else "held-out CIF",n=0,with_predictions=0,
                 eligible_predictions=0,target_n=0,hits=0,mae=None)
    rows=[]
    errors=[]
    t=time.monotonic()
    with dst.with_suffix(".jsonl").open("x",buffering=1) as f:
        for case in generate_cases(a.run,a.mode):
            summary["n"]+=1
            summary["target_n"]+=case["reference"] is not None
            row=dict(id=case["id"],target=case["reference"],status="NO_ENDPOINT",predicted=None,error=None,
                     geometry_ok=case.get("reasonable"))
            try:
                value=case.get("cached")
                if not a.run:
                    value=proxy(Structure.from_str(case["cif"],fmt="cif"))
                elif proxy and case.get("state_path"):
                    value=proxy(Structure.from_dict(json.loads(Path(case["state_path"]).read_text())))
                if value is not None:
                    if not math.isfinite(value):
                        raise ValueError("nonfinite property estimate")
                    row.update(status="PASS",predicted=value)
                    summary["with_predictions"]+=1
                    if case["reference"] is not None and (not a.run or case["reasonable"]):
                        error=abs(value-case["reference"])
                        row["absolute_error"]=error
                        errors.append(error)
                        summary["hits"]+=error<=CFG["property_bounds"][a.mode]
                        summary["eligible_predictions"]+=1
            except Exception as exc:
                row.update(status="FAIL",error=repr(exc))
            rows.append(row)
            f.write(json.dumps(row,allow_nan=False)+"\n")
    if errors:
        summary["mae"]=sum(errors)/len(errors)
    summary["wall_seconds"]=time.monotonic()-t
    assert not torch.cuda.is_initialized()
    with dst.with_suffix(".json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(summary,flush=True)


if __name__=="__main__":
    main()
