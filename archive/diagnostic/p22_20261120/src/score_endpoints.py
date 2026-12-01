"""CPU OAM-S/L single points only, with frozen reference reuse."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time

from pymatgen.core import Structure
from physical_diagnostics import physical
from p22_data import OUT,locked,jdump,read,save,sha,store


@lru_cache
def baseline():
    return {(q["candidate_id"],q["arm"]):q for q in read(locked("results/p21/mlip_results.json"))}


def score(q):
    start=time.monotonic()
    cid,arm=q["candidate_id"],q["arm"]
    if q["status"]!="OK":
        return dict(id=cid,arm=arm,physical_status="UNAVAILABLE_GEOMETRY",reason=q["error"])
    if arm in ("N0","N1"):
        old=baseline()[cid,{"N0":"R0","N1":"R1"}[arm]]
        values={k:old.get(k) for k in ("physical_status","OAML_status","OAMS_energy_eV_atom",
                    "OAMS_MaxF_eV_A","OAML_energy_eV_atom","physical_error","OAML_error")}
        source="P21_SAME_INPUT_ARCHIVE"
    else:
        path=OUT/q["structure_path"]
        assert sha(path)==q["structure_sha"]
        st=Structure.from_dict(read(path))
        values=physical(st)
        source="P22_compute-2_SINGLE_POINT"
    return dict(**values,id=cid,arm=arm,source=source,seconds=time.monotonic()-start,geometry_sha=q["structure_sha"])


def main():
    work=read(OUT/"pilot_C_results.json")
    if read(OUT/"C_gate.json")["pass"]:
        work+=read(OUT/"scale_C_results.json")
    with (OUT/"mlip_progress.jsonl").open("x",buffering=1) as f, ProcessPoolExecutor(max_workers=4) as pool:
        result=[]
        for row in pool.map(score,work,chunksize=1):
            result.append(row)
            f.write(jdump(row)+"\n")
    store(OUT/"mlip_singlepoints.csv",result)
    save(OUT/"MLIP_summary.json",dict(n=len(result),status=Counter(q["physical_status"] for q in result)))
    print(len(result),Counter(q["physical_status"] for q in result),flush=True)


if __name__=="__main__":
    main()
