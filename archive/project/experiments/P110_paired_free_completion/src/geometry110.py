"""P96 CPU, retaining request failures and only reusing exact string+seed jobs."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import os
import threading
import time
import functools
import sys
from io110 import *

def eligible(r):
    return r["terminal"]=="NATURAL_EOS" and r["readout_status"]=="OK" and bool(r["slices"])

def key(r):
    return digest(f"{r['reconstruction_seed']}|{r['slices']}")

def main(stage):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    from guarded_cpu96 import GeometryDeadline
    from replay95 import copies
    from pymatgen.core import Structure
    records=read(D/stage/"generated.json")
    assert len(records)==read(D/stage/"generation_receipt.json")["records"]
    pairs={key(r):r for r in records if eligible(r)}
    root=D/stage/"p96"
    root.mkdir()
    Path(os.environ["SLICES_MODEL_CACHE"]).mkdir(parents=True,exist_ok=True)
    copies()
    started=time.monotonic()
    local=threading.local()
    workers=[]
    lock=threading.Lock()
    def job(item):
        jid,r=item
        raw=r["slices"]
        folder=root/"work"/jid
        seed=r["reconstruction_seed"]
        assert key(r)==jid
        if not hasattr(local,"guard"):
            local.guard=GeometryDeadline(root/"workers"/threading.current_thread().name)
            with lock:workers.append(local.guard)
        output=local.guard.call(raw,seed,0,folder)
        assert output["input_sha256"]==digest(raw)
        d=output.get("diagnostics",{})
        status=output["status"]
        cif=output.get("cif")
        structure_json=None
        parsed=False
        parse_error=None
        if cif:
            p=Path(cif)
            assert sha(p)==output["cif_sha256"]
            try:
                g=Structure.from_file(p)
                structure_json=str(p.with_suffix(".json"))
                assert Path(structure_json).exists() and len(g)>0
                parsed=True
            except (ValueError,IndexError,TypeError,RuntimeError,KeyError) as e:
                parse_error=repr(e)
        item=dict(key=jid,status=status,reason=output.get("reason"),parsed=parsed,native_valid=output.get("native_pass"),
            relax_converged=d.get("relax_converged"),relax_ran=d.get("relax_ran"),
            valid=status=="UNIQUE_CIF" and parsed,cif=cif,cif_sha256=output.get("cif_sha256"),
            structure_json=structure_json,structure_sha256=sha(structure_json) if parsed else None,parse_error=parse_error,
            source_path=str(folder/"guarded_result.json") if (folder/"guarded_result.json").is_file() else str(folder/"deadline.json"))
        save(folder/"delivery.json",item)
        return item
    table={}
    try:
        with ThreadPoolExecutor(max_workers=16) as ex:
            for i,item in enumerate(ex.map(job,sorted(pairs.items())),1):
                table[item["key"]]=item
                if i%24==0:print(stage,"P96",i,len(pairs),time.monotonic()-started,flush=True)
    finally:
        for w in workers:w.stop()
    if not pairs:raise ValueError("No eligible actual completions")
    out=[]
    for r in records:
        ref=table[key(r)] if eligible(r) else dict(status=r["readout_status"],valid=False,native_valid=False,parsed=False,
             relax_converged=None,relax_ran=None,cif=None,cif_sha256=None,structure_json=None,structure_sha256=None)
        out.append(r|dict(geometry=ref))
    save(D/stage/"endpoint_records.json",out)
    save(D/stage/"geometry_receipt.json",dict(input=len(records),unique_jobs=len(pairs),workers=16,seconds=time.monotonic()-started,
           status_counts=dict(Counter(x["geometry"]["status"] for x in out)),exact_work_reuse=len([r for r in records if eligible(r)])-len(pairs),
           job_identity="complete ordered SLICES and per-crystal reconstruction seed"))
if __name__=="__main__":main(sys.argv[1])
