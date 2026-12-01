"""Evaluate only the sealed WBM evaluation structure manifest."""
import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from pymatgen.core import Structure

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
P76=OUT.parent/"P76_bidirectional_structure_property_mattergpt"


def official_predict():
    sys.path.insert(0,str(P76/"src"))
    from alignn_eval import load_asset
    from alignn.graphs import Graph
    from jarvis.core.atoms import Atoms
    import torch
    torch.set_num_threads(1)
    model,config,ids,meta=load_asset("ALIGNN_eform")
    model_sha=meta["weights_sha"]

    @torch.inference_mode()
    def predict(s):
        atoms=Atoms(lattice_mat=s.lattice.matrix,coords=s.frac_coords,
                    elements=[site.specie.symbol for site in s],cartesian=False)
        g,lg=Graph.atom_dgl_multigraph(atoms,cutoff=config["cutoff"],max_neighbors=config["max_neighbors"],
           neighbor_strategy=config["neighbor_strategy"],atom_features=config["atom_features"],
           use_canonize=config["use_canonize"],compute_line_graph=True)
        return model([g,lg,torch.tensor(atoms.lattice_mat)]).reshape(-1).item()

    return predict,model_sha


def p0_predict():
    sys.path.insert(0,str(ROOT/"scripts"))
    from property_proxy import get_eform
    import torch
    torch.set_num_threads(1)
    return get_eform(),json.loads((OUT.parent/"P65_evaluation_reliability_audit/p0_validation/model_identity.json").read_text())["checkpoint_sha"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=("ALIGNN","P0"))
    parser.add_argument("--input-sha",required=True)
    args=parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise SystemExit("CPU-only evaluator requires CUDA_VISIBLE_DEVICES empty")
    raw=(OUT/"provenance/evaluation_structures.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.input_sha:
        raise RuntimeError("Frozen evaluation manifest identity mismatch")
    rows=[json.loads(line) for line in raw.splitlines()]
    order=[r["material"] for r in rows]
    if len(order)!=len(set(order)) or not order:
        raise ValueError("Missing or duplicated evaluation IDs")
    start=time.monotonic()
    predict,model_sha=official_predict() if args.kind=="ALIGNN" else p0_predict()
    failures=0
    with (OUT/"evaluators"/f"D1D3_{args.kind}.jsonl").open("x",buffering=1) as stream:
        for i,r in enumerate(rows,1):
            try:
                value=float(predict(Structure.from_dict(r["structure"])))
                if not math.isfinite(value):
                    raise ValueError("Invalid scalar")
                err=None
            except (ValueError,KeyError,RuntimeError) as error:
                value=None
                err=repr(error)
                failures += 1
            stream.write(json.dumps(dict(material=r["material"],structure_sha=r["final_structure_sha256"],
                   prediction_eV_per_atom=value,error=err,model_sha=model_sha),allow_nan=False)+"\n")
            if i==1 or i%100==0:
                print(args.kind,i,failures,round(time.monotonic()-start,2),flush=True)
    import torch
    receipt=dict(n=len(rows),failed=failures,wall_s=time.monotonic()-start,cuda_initialized=torch.cuda.is_initialized(),model_sha256=model_sha)
    (OUT/"evaluators"/f"D1D3_{args.kind}_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":
    main()
