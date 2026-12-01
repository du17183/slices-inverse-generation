"""Exercise the real frozen geometry path through the process deadline."""
from pathlib import Path
from time import monotonic,process_time

from evidence96 import D,HIST,M,cpu,digest,dump,read,usage
from guarded_cpu96 import GeometryDeadline
from replay95 import copies


def main():
    cpu()
    start,c=monotonic(),process_time()
    copies()
    data=read(HIST/"manifests/history_rows.json")
    target=min((x for x in data if x["reasonable"] and x["quotient_components"]==1 and x["reconstruct_cpu"]>0),
               key=lambda v:v["reconstruct_cpu"])
    folder=D/"real_watchdog_regression"
    with GeometryDeadline(folder/"workers") as guard:
        out=guard.call(target["raw"],target["reconstruction_rng_seed"],target["index"],folder/"sample",
                      certificate=target["parser_hash"])
    assert out["status"]=="UNIQUE_CIF" and out["cif_sha256"]==digest(target["cif"])==target["cif_sha"]
    dump(M/"hard_deadline_real_regression.json",dict(success=True,input=target["id"],output_cif=out["cif"],
                         sha=out["cif_sha256"],subprocess_reaped=guard.process is None,**usage(start,c)))


if __name__=="__main__":
    main()
