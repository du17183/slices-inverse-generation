"""Use P76-R frozen ALIGNN on the same relaxed endpoints as frozen P0."""
from pathlib import Path
import math
import os
import sys
import time

from pymatgen.core import Structure
from common77 import EXP,OUT,cases,dump,read
sys.path.insert(0,str(EXP/"P76R_bsp_evaluation_and_training/src"))
from predict76r import official_predict

def main(step):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    predict,digest=official_predict()
    identity=EXP/"P76_bidirectional_structure_property_mattergpt/evaluators/alignn_runtime_identity.json"
    assert digest==read(identity)["ALIGNN_eform"]["weights_sha"]
    seen=set()
    start=time.monotonic()
    n=read(OUT/"configs/execution_lock.json")["requests_per_case"]
    pending=cases(step)
    while len(seen)<len(pending)*n:
        before=len(seen)
        for c in pending:
            for p in sorted((OUT/"reconstruction/results"/c).glob("*.json")):
                key=(c,p.name)
                if key in seen:
                    continue
                r=read(p)
                dest=OUT/"evaluators/alignn"/c/p.name
                if dest.exists():
                    assert read(dest)["sample_id"]==r["sample_id"] and read(dest)["weights_sha"]==digest
                else:
                    value=None
                    error="INELIGIBLE"
                    if r.get("structure_json") and r["reasonable"]:
                        try:
                            x=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
                            v=float(predict(x))
                            if not math.isfinite(v):
                                raise ValueError("Nonfinite prediction")
                            value,error=v,None
                        except (RuntimeError,ValueError,KeyError) as exc:
                            error=repr(exc)
                    dump(dest,dict(sample_id=r["sample_id"],prediction=value,error=error,weights_sha=digest))
                seen.add(key)
        if len(seen)!=before:
            print("ALIGNN",len(seen),len(pending)*n,flush=True)
        else:
            if time.monotonic()-start>7200:
                raise TimeoutError("Reconstruction missing")
            time.sleep(3)
    dump(OUT/"evaluators"/f"receipt_{step}.json",dict(count=len(seen),weights_sha=digest,wall_s=time.monotonic()-start))

if __name__=="__main__":
    main(int(sys.argv[1]))
