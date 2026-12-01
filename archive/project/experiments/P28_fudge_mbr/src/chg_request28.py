"""Build immutable in-domain calibration/validation and endpoint requests."""
import time
from io28 import HERE,ROOT,dump,read
from proxy_inference28 import split_groups

def main():
    groups=split_groups()
    records=[dict(id=r["Group_ID"],cohort=kind,format="cif",value=r["CIF"],energy=float(r["Energy"]),slices=r["SLICES"])
              for kind in ("calibration","validation") for r in groups[kind]]
    locked=HERE/"data/locked_candidate_pool_pre_scores.json"
    until=time.monotonic()+40
    while not locked.exists():
        if time.monotonic()>until:
            raise TimeoutError("candidate source not yet available")
        time.sleep(1)
    for r in read(locked):
        if r["valid"]:
            records.append(dict(id=r["sample_id"],cohort="generated",format="json",
                value=read(ROOT/r["endpoint_json"]),energy=None,slices=r["first_eos_body"]))
    dump(HERE/"data/chgnet_requests.json",records)

if __name__=="__main__":
    main()
