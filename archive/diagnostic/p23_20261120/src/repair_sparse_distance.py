"""Rerun only the single case affected by the inherited 4 Å distance cap."""
import warnings

import numpy as np
from pymatgen.core import Structure

from p22_data import calibration
from p23_common import OUT,read,rows,save,sha,store
from native_updates import job


def main():
    warnings.filterwarnings("ignore")
    old=OUT/"B_attempt01"
    old_data=read(old/"B_updates.json")
    old_trace=rows(old/"threshold_update_trace.csv")
    affected={(q["id"],q["start"]) for q in old_data if q["min_distance_A"] is None}
    assert affected=={("A-CIF-01","original")}
    assert {(q["id"],q["start"]) for q in old_trace if q["candidate_min_A"]==""}==affected
    calibration()
    case=next(iter(affected))
    base,results=job(case)
    assert base is not None and all(q["status"]=="OK" for q,_,_,_ in results)
    folder=OUT/"update_geometries"
    save(folder/("A-CIF-01_original_initial.json"),base)
    common={e for q,s,tr,keys in results for e in keys}
    new=[]
    new_trace=[]
    for q,s,t,_ in results:
        dest=folder/(q["id"]+"_"+q["start"]+"_"+q["arm"]+".json")
        save(dest,s)
        cif=dest.with_suffix(".cif")
        Structure.from_dict(s).to(filename=str(cif))
        q.update(shared_nonedge_universe=len(common),nonedge_rate=q["false_n"]/len(common) if common else 0.,
                 endpoint=str(dest.relative_to(OUT)),endpoint_sha=sha(dest),cif=str(cif.relative_to(OUT)),
                 cif_sha=sha(cif),preflight_seconds=base["prep_wall_s"])
        assert q["min_distance_A"]>4. and q["status"]=="OK"
        new.append(q)
        new_trace.extend(t)
    replacement={q["arm"]:q for q in new}
    finalized=[replacement[q["arm"]] if (q["id"],q["start"])==case else q for q in old_data]
    traces={(q["arm"],q["round"]):q for q in new_trace}
    checked=[traces[q["arm"],int(q["round"])] if (q["id"],q["start"])==case else q for q in old_trace]
    assert len(checked)==1200 and len(finalized)==200
    save(OUT/"B_updates.json",finalized)
    store(OUT/"threshold_update_trace.csv",checked)
    print(case,"5 corrected endpoint records, 30 traces",len(finalized),len(checked),flush=True)


if __name__=="__main__":
    main()
