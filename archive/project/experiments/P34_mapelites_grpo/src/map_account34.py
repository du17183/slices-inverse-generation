"""Materialize per-pool physical counters and proxy-only outcome descriptors."""
from pathlib import Path
from collections import Counter
from statistics import mean
from io34 import HERE,DATA,read,dump,csv_out,A

def main():
    raw={}
    time=[]
    for f in sorted((HERE/"runs/map").glob("*/*/rounds.json")):
        sample=read(f)
        method=f.parent.name
        pool=f.parent.parent.name
        got=[r for batch in sample for r in batch["requests"]]
        assert len(got)==A["candidate_budget"]==len({r["sample_id"] for r in got})
        raw.update({r["sample_id"]:r for r in got})
        keys=("forward_calls","padded_model_slots","committed_tokens","prefix_tokens","sampled_tokens",
              "cpu_work_s","reconstruction_cpu_s","end_to_end_batch_s","wall_s")
        counts=Counter()
        event_file=f.parent/"archive.json"
        for r in read(event_file)["events"]:
            counts[r["reason"]]+=1
        t={k:sum(r["timing"][k] for r in sample) for k in keys}
        time.append(dict(pool=pool,producer=method,requests=len(got),
              reasonable=sum(r["reasonable"] for r in got),reconstructed=sum(r["full_reconstruction"] for r in got),
              distinct_string=sum(r["readout_status"]=="OK" for r in got),
              unique_raw_string=len({r["slices"] for r in got if r["readout_status"]=="OK"}),
              structural_duplicate=counts["STRUCTURE_DUPLICATE"],heldout=counts["HELDOUT_EXCLUDED"],
              new_cells=counts["NEW_CELL"],molecular_unique=counts["NEW_CELL"]+counts["BINARY_TIE_KEEP_FIRST"],**t))
    stats=[]
    for t in read(DATA/"map_pilot.json")["statistics"]:
        selected=[raw[r] for r in t["selected_ids"]]
        assert all(r["reasonable"] for r in selected)
        errors=[abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"]) for r in selected if "eform_proxy" in r]
        stats.append(dict(pool=t["pool"],method=t["method"],basis=t["basis"],n_selected=len(selected),
                          n_proxy=len(errors),proxy_mae=mean(errors) if errors else None,proxy_hits=sum(x<=.35 for x in errors),
                          reasonable=t["reasonable"],canonical_outputs=t["canonical_count"],canonical_missing=t["canonical_fail"],
                          exact_strings=t["strings"],unique_crystals=t["output_count"]))
    csv_out(DATA/"map_candidate_costs.csv",time)
    csv_out(DATA/"map_portfolio_proxy.csv",stats)
    print("Verified map physical and endpoint identity",len(raw),len(stats),flush=True)

if __name__=="__main__":
    main()
