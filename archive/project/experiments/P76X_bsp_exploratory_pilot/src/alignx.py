"""Predict on reconstructed structures only, using the frozen P76 official evaluator."""
import json
import math
import os
from pathlib import Path
import sys
import time

from pymatgen.core import Structure

OUT=Path(__file__).resolve().parents[1]
P76=OUT.parent/"P76_bidirectional_structure_property_mattergpt"
P76R=OUT.parent/"P76R_bsp_evaluation_and_training"
sys.path.insert(0,str(P76R/"src"))
from predict76r import official_predict


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    out=OUT/"evaluators/alignn"
    out.mkdir(exist_ok=True)
    predict,model_sha=official_predict()
    expected=json.loads((P76/"evaluators/alignn_runtime_identity.json").read_text())["ALIGNN_eform"]["weights_sha"]
    assert model_sha==expected
    start=time.monotonic()
    seen=set()
    look=(OUT/"reconstruction/results")
    cases=("A0","A0-T","A1","A2","A3","A4","A1eq","A2eq","A3eq","A4eq")
    n=json.loads((OUT/"configs/execution_lock.json").read_text())["requests_per_case"]
    simulated=len(cases)*n
    idle_deadline=time.monotonic()+14400
    while len(seen)<simulated:
        active=False
        for case in cases:
            dest=out/case
            dest.mkdir(exist_ok=True)
            for record in sorted((look/case).glob("*.json")):
                key=(case,record.name)
                if key in seen:
                    continue
                active=True
                r=json.loads(record.read_text())
                path=dest/record.name
                value=None
                msg="INELIGIBLE"
                if path.exists():
                    previous=json.loads(path.read_text())
                    assert previous["sample_id"]==r["sample_id"] and previous["weights_sha"]==expected
                else:
                    if r.get("structure_json") and r["reasonable"]:
                        state=Path(r["evidence_dir"])/r["structure_json"]
                        try:
                            pred=float(predict(Structure.from_dict(json.loads(state.read_text()))))
                            if not math.isfinite(pred):
                                raise ValueError("nonfinite")
                            value=pred
                            msg=None
                        except (RuntimeError,ValueError,KeyError) as e:
                            msg=repr(e)
                    payload=dict(sample_id=r["sample_id"],prediction=value,error=msg,weights_sha=model_sha)
                    temp=path.with_suffix(".partial")
                    temp.write_text(json.dumps(payload,allow_nan=False)+"\n")
                    temp.replace(path)
                seen.add(key)
                if len(seen)%200==0:
                    print("ALIGNN",len(seen),simulated,flush=True)
        if not active:
            if time.monotonic()>idle_deadline:
                raise TimeoutError("ALIGNN waiting on missing CPU reconstruction outputs")
            time.sleep(5)
    receipt=dict(count=len(seen),elapsed_s=time.monotonic()-start,weights_sha=model_sha)
    (OUT/"evaluators/ALIGNN_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
