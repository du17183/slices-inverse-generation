"""Use checked archival baselines and CPU NequIP single points on new endpoints."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time
import traceback

from pymatgen.core import Structure

from p21_common import OUT,P18,old_hashes,read,save,sha,store
from physical_diagnostics import physical


def baseline(q):
    p=P18/"fixed"/q["candidate_id"]/"baseline.json"
    assert old_hashes()[str(p.relative_to(P18.parents[1]))]==sha(p)
    data=read(p)["s0" if q["arm"]=="R0" else "native_s1"]
    return {**data,"evidence":"ARCHIVED_MATCHED_OAM_S_L","baseline_sha":sha(p)}


def score(row):
    ident={"candidate_id":row["candidate_id"],"arm":row["arm"],"subset":row["subset"]}
    t=time.monotonic()
    try:
        if row["arm"] in ("R0","R1"):
            obs=baseline(row)
        else:
            f=OUT/row["structure_path"]
            s=Structure.from_dict(read(f))
            obs={**physical(s),"evidence":"P21_compute-2_CPU_SINGLE_POINT","endpoint_sha":sha(f)}
        return dict(**ident,**obs,mlip_seconds=time.monotonic()-t)
    except Exception as exc:
        return dict(**ident,physical_status="FAIL_MLIP_WRAPPER",physical_error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),mlip_seconds=time.monotonic()-t)


def main(phase):
    matched=phase=="mlip_matched"
    prefix="mlip_matched" if matched else "mlip"
    runs=("variable_matched",) if matched else ("pilot","expansion")
    if not matched and (OUT/"variable_results.json").exists():
        runs+=("variable",)
    work=[q for run in runs for q in read(OUT/(run+"_results.json"))
          if q["status"]=="OK"]
    assert len({(q["candidate_id"],q["arm"]) for q in work})==len(work)
    result=[]
    with ProcessPoolExecutor(max_workers=4) as pool,(OUT/(prefix+"_progress.jsonl")).open("x",buffering=1) as f:
        from p21_common import jdump
        for q in pool.map(score,work,chunksize=1):
            result.append(q)
            f.write(jdump(q)+"\n")
    store(OUT/(prefix+"_singlepoints.csv"),result)
    save(OUT/(prefix+"_results.json"),result)
    print(len(result),Counter(r["physical_status"] for r in result),flush=True)


if __name__=="__main__":
    import sys
    main(sys.argv[1])
