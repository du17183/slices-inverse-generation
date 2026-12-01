"""Stream frozen-generation blocks through immutable P96, with isolated deadlines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait,FIRST_COMPLETED
from pathlib import Path
import os
import threading
import time

from common97 import *
from guarded_cpu96 import GeometryDeadline
from replay95 import copies


def cells():
    for item,c in read(M/"cases.json").items():
        for i,t in enumerate(TARGETS):
            yield cell_id(c["training_seed"],c["method"],i),c,i


def options():
    return {cell:(c,ti,read(M/f"requests_{c['training_seed']}_T{ti+1}.json")) for cell,c,ti in cells()}


def packets(index):
    for k,(c,ti,roster) in index.items():
        for f in sorted((T/"generation"/k).glob("block_*.json")):
            lo=int(f.stem.split("_")[1])
            assert 0<=lo<N and lo%BATCH==0
            yield k,c,ti,roster[lo:lo+BATCH],f


def job(k,q):
    i=q["candidate_id"]
    root=T/"reconstruction"/k/f"{i:04d}"
    out=root/"receipt.json"
    began=time.monotonic()
    raw=q["slices"]
    sha_raw=hashlib.sha256(raw.encode()).hexdigest()
    if out.is_file():
        old=read(out)
        assert old["sample_id"]==q["sample_id"] and old["input_sha256"]==sha_raw
        return old["status"],False
    if not hasattr(local,"guard"):
        spec=H/"runtime"/"reconstruction_supervisors"/threading.current_thread().name
        local.guard=GeometryDeadline(spec)
        with mutex:
            supervisors.append(local.guard)
    output=None
    if q["first_eos"] is None or q["readout_status"]!="OK" or not raw:
        status="INVALID_STRUCTURE"
        reason="Frozen completion readout invalid"
        native=False
        cert=None
        utc=None
        d=dict(diagnostic_readout=q["readout_status"])
    else:
        output=local.guard.call(raw,q["rng_seed"]+i,i,root)
        status=output["status"]
        reason=output.get("reason",status)
        native=output.get("native_pass")
        cert=output.get("graph_cert_sha256")
        utc=output.get("cif_sha256")
        d=output.get("diagnostics",{})
        assert output["input_sha256"]==sha_raw
    r=dict(sample_id=q["sample_id"],request_id=q["request_id"],case=k,index=i,method=q["method"],
            cohort_seed=q["cohort_seed"],target=q["condition"]["formation_energy_per_atom"],
            checkpoint_sha256=q["weight_sha"],rng=q["rng_seed"],status=status,reason=reason,
            input_sha256=sha_raw,graph_native=native,graph_cert_sha256=cert,matrix_solved=output.get("matrix_solved",False) if output else False,
            cif=None,cif_sha256=utc,structure_json=None,physical_wall_s=time.monotonic()-began,
            extra_p96_receipt=str(root/"guarded_result.json") if (root/"guarded_result.json").exists() else str(root/"deadline.json") if (root/"deadline.json").exists() else None,
            diagnostics={"geometry":d.get("geometry"),"relax":d.get("relax_converged"),"matrix":d.get("system_residual")})
    if status=="UNIQUE_CIF":
        rp=Path(output["cif"])
        js=rp.with_suffix(".json")
        assert rp.is_file() and js.is_file() and sha(rp)==utc
        r.update(cif=str(rp),structure_json=str(js),structure_sha256=sha(js))
    if status=="PARAMETERIZED_FAMILY":
        r["relative_translation_dof"]=output["family"]["relative_translation_dof"]
    dump(out,r)
    return status,True


def main(n):
    global local,mutex,supervisors
    from collections import Counter
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify(M/"formal_requests.sha256")
    copies()
    local=threading.local()
    mutex=threading.Lock()
    supervisors=[]
    waiting=set()
    seen=set()
    processed=Counter()
    start=time.monotonic()
    last=start
    try:
        with ThreadPoolExecutor(max_workers=n) as pool:
            while len(seen)<48*(N//BATCH) or waiting:
                for k,c,ti,roster,packet in packets(index):
                    if packet in seen or len(waiting)>n*6:
                        continue
                    z=read(packet)
                    assert z["weight_sha"]==c["sha256"] and len(z["records"])==len(roster)==BATCH
                    for q,a in zip(z["records"],roster,strict=True):
                        assert q["request_id"]==a["request_id"] and q["rng_seed"]==a["rng"] and q["condition"]==a["condition"] and q["target_id"]==ti+1
                        waiting.add(pool.submit(job,k,q))
                    seen.add(packet)
                    last=time.monotonic()
                if waiting:
                    done,waiting=wait(waiting,timeout=1,return_when=FIRST_COMPLETED)
                    for f in done:
                        status,new=f.result()
                        processed[status]+=1
                    if done:
                        last=time.monotonic()
                        total=sum(processed.values())
                        if total%50<len(done):
                            print("P96",total,48*N,dict(processed),flush=True)
                else:
                    s=M/"gpu_generation_summary.json"
                    if s.is_file() and any(read(s)["exit_codes"]) and len(seen)<48*(N//BATCH):
                        raise RuntimeError("Incomplete generation stopped P96 feed")
                    if time.monotonic()-last>1200:
                        raise TimeoutError("No frozen generation or geometry progress")
                    time.sleep(1)
    finally:
        for p in supervisors:
            p.stop()
    assert sum(processed.values())==48*N
    dump(M/"reconstruction_done.json",dict(status="PASS",n=sum(processed.values()),wall_s=time.monotonic()-start,workers=n,counts=processed))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=24)
    config=parser.parse_args()
    index=options()
    main(config.workers)
