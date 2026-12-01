"""Evaluate the pinned formation-energy proxy on split-conformal and true validation CIF."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
import sys
import time

from io28 import HERE,ROOT,P26,P27,PLAN,dump,rows,csv_out,digest

sys.path.insert(0,str(ROOT/"scripts"))
from property_proxy import get_eform
from pymatgen.core import Structure

MODEL=None
WORKERS=12


def split_groups():
    data=P27/"data_manifest"
    tr=rows(data/"A_train.csv")
    val=rows(data/"A_val.csv")
    raw={r["Group_ID"]:r for r in rows(P26/"reports/P26_dataset_A_manifest.csv")}
    ranked=sorted(tr,key=lambda r:hashlib.sha256(("P28|calibration|"+r["Group_ID"]).encode()).hexdigest())
    cut=int(len(ranked)*PLAN["prefix_calibration_group_fraction"])
    calibration=ranked[:cut]
    train=ranked[cut:]
    keys=lambda rows_:{r["Group_ID"] for r in rows_}
    assert len(tr)==1847 and len(val)==238
    assert not (keys(train)&keys(calibration) or keys(train)&keys(val) or keys(calibration)&keys(val))
    output={}
    for name,group in (("fit",train),("calibration",calibration),("validation",val)):
        out=[]
        for r in group:
            a=raw[r["Group_ID"]]
            assert a["CIF_SHA256"]==r["CIF_SHA256"] and a["Structure_ID"]==r["Structure_ID"]
            assert float(a["Formation_Energy_eV_per_atom"])==float(r["Energy"])
            out.append(dict(**r,CIF=a["CIF"],Composition=a["Composition"],Cohort=name))
        output[name]=out
    return output


def init():
    global MODEL
    MODEL=get_eform()


def predict(row):
    try:
        s=Structure.from_str(row["CIF"],fmt="cif")
        f=MODEL(s)
        if not math.isfinite(f):
            raise ArithmeticError("non-finite P0 prediction")
        error=""
    except (RuntimeError,ValueError,ArithmeticError,KeyError,TypeError) as exc:
        f=None
        error=f"{type(exc).__name__}: {exc}"
    return dict(group=row["Group_ID"],cohort=row["Cohort"],value=f,
                target=float(row["Energy"]),composition=row["Composition"],error=error)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    groups=split_groups()
    outfile=HERE/"data"/"proxy_P0_CPU_predictions.csv"
    started=time.monotonic()
    ordered=groups["calibration"]+groups["validation"]
    sources=(ROOT/"scripts"/"property_proxy.py",
        ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json",
        *sorted((ROOT/"runtime/cache/slices_nequip").glob("NequIP-OAM-L-*.pth")))
    assert len(sources)==3
    print("P0 independent calibration/validation",len(ordered),flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=init) as pool:
        rec=[]
        for i,r in enumerate(pool.map(predict,ordered,chunksize=4),1):
            rec.append(r)
            if i%50==0:
                print("P0 completed",i,flush=True)
    csv_out(outfile,rec)
    csv_out(HERE/"data"/"predictor_group_lock.csv",
            [dict(group=r["Group_ID"],cohort=name,cif_sha256=r["CIF_SHA256"])
             for name,rs in groups.items() for r in rs])
    dump(HERE/"data"/"proxy_P0_receipt.json",dict(n=len(rec),workers=WORKERS,
        timing_s=time.monotonic()-started,failures=sum(r["value"] is None for r in rec),
        sources={str(p.relative_to(ROOT)):digest(p) for p in sources},output_SHA256=digest(outfile)))
    print("P0 exact inference completed",len(rec),flush=True)


if __name__=="__main__":
    main()
