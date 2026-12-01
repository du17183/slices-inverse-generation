"""Generate the locked C2 teacher cohort on one idle H20."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for folder in ("repositories/SLICES-v4.0.2/src","experiments/P16_constraint_validation/src"):
    sys.path.insert(0,str(ROOT/folder))
import slices.core
import generate

import os
import time

from common36 import HERE, DATA, RUN, PLAN, SEED, STOI, dump, read, native, digest
from constraints import Grammar
from gpu30 import GPU
from model24 import load_m1
from sample36 import generate, prefix_parity


class Resource(GPU):
    def validate(self):
        if self.error is not None:
            raise RuntimeError("P36 resource conflict") from self.error
        if self.elapsed()+getattr(self,"earlier",0)>PLAN["gpu_hard_seconds"]:
            raise TimeoutError("P36 aggregate holding time hard limit")


def main():
    gate=read(DATA/"cpu_contract.json")
    assert gate["gates"]=="PASS" and gate["design_sha"]==digest(HERE/"config/design.json")
    g=Grammar(STOI)
    m,i=load_m1("eform",SEED)
    assert i["sha256"]==read(DATA/"identities.json")[str(SEED)]["sha256"]
    assert len(read(DATA/"teacher_requests.json"))==PLAN["teacher_conditions"]*PLAN["samples_per_condition"]
    scope=read(HERE/"config/gpu_device.json")
    assert scope["index"]==PLAN["gpu_physical_index"]
    assert scope["uuid"]==os.environ.get("CUDA_VISIBLE_DEVICES")
    resource=Resource(scope["uuid"],HERE/"logs/teacher_gpu.csv")
    dump(DATA/"teacher_start.json",{"uuid":resource.uuid,"timestamp":time.time()})
    try:
        m.eval().requires_grad_(False).cuda()
        n=sorted(native("train"),key=lambda r:len(r["ids"]))[len(native("train"))//2]
        dump(DATA/"gpu_parity.json",prefix_parity(m,g,n))
        generate(m,g,read(DATA/"teacher_requests.json"),"C2",RUN/"teacher","teacher",i["sha256"],
                 resource,teacher_tape=True)
        resource.validate()
        dump(DATA/"teacher_gpu_receipt.json",dict(uuid=resource.uuid,held_s=resource.elapsed(),status="PASS"))
    except BaseException as failure:
        dump(DATA/"teacher_gpu_failure.json",dict(uuid=resource.uuid,held_s=resource.elapsed(),reason=repr(failure)))
        raise
    finally:
        resource.finish()


if __name__=="__main__":
    main()
