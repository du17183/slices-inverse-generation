"""Apply the identical CPU HTS band gap model and preserve proxy evidence per request."""
import json
import math
import os
from pathlib import Path
import sys

import torch
from pymatgen.core import Structure

P15=Path(__file__).resolve().parents[1]
P14=P15.parent
sys.path.insert(0,str(P14/"scripts"))
from property_proxy import get_gap

config=json.loads((P15/"configs/pilot.json").read_text())
p14_cfg=json.loads((P14/"configs/development.json").read_text())
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
torch.set_num_threads(1)
model=get_gap()
for b in config["blocks"]:
    for arm in config["arms"]:
        f=P15/"runs"/b["run"]/arm/"evaluation"
        rows=json.loads((f/"outcomes.json").read_text())
        with (f/"proxy_results.jsonl").open("x",buffering=1) as log:
            for r in rows:
                row=dict(candidate_id=r["candidate_id"],status="NO_ENDPOINT",gap=None,eform=None,eligible=False,
                         hit=False,condition=r["condition"])
                if r["full_reconstruction"]:
                    try:
                        g=Structure.from_dict(json.loads((f/r["structure_json"]).read_text()))
                        gap=model(g)
                        if not math.isfinite(gap):
                            raise ValueError("Nonfinite gap")
                        row.update(status="PASS",gap=gap,eform=r.get("eform_proxy"))
                    except Exception as e:
                        row.update(status="FAIL",error=repr(e),eform=r.get("eform_proxy"))
                    p={"formation_energy_per_atom":row["eform"],"band_gap":row["gap"]}
                    if r["reasonable"] and all(p[k] is not None for k in r["condition"]):
                        errors={k:abs(p[k]-x) for k,x in r["condition"].items()}
                        row.update(eligible=True,absolute_errors=errors,hit=all(e<=p14_cfg["property_bounds"][k] for k,e in errors.items()))
                log.write(json.dumps(row,allow_nan=False)+"\n")
        print(b["run"],arm,flush=True)
assert not torch.cuda.is_initialized()
