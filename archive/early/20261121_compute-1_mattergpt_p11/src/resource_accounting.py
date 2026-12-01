"""Report observed timing receipts with their units and identify missing resource costs."""
from collections import defaultdict

from common import OUT,P10,load_csv,write_csv

def main():
    source=load_csv(OUT/"audit/Candidate_Master_Table.csv")
    buckets=defaultdict(list)
    for r in source:
        buckets[r["cohort"]].append(r)
    output=[]
    for cohort,rs in buckets.items():
        reported=[float(r["generation_wall_seconds_per_request"]) for r in rs if r["generation_wall_seconds_per_request"]]
        output.append(dict(stage="generation",scope=cohort,rows_with_timing=len(reported),n_request_rows=len(rs),
            recorded_seconds=sum(reported),recorded_unit="sum of archived request-amortized seconds; no dedup/concurrency inference",
            GPU_device_hours=None,CPU_core_hours=None,DFT_node_hours=None))
    jobs=load_csv(P10/"replay/physical_stage_costs.csv")
    for phase,field,detail in (
        ("whole_SLI2Cry_work_item","decode_seconds","sum across unique jobs; includes components below"),
        ("SLICES_parse_inside_decoder","parse","nested, not all prior validation checks"),
        ("SLI2Cry_topological_embedding","topological_embedding","nested"),
        ("GFN_FF","gfnff","nested"),
        ("Stage_2_fit","geometric_fit","nested"),
        ("MLIP_refinement","relaxer","nested; does not include unrelated old MLIP jobs")):
        values=[float(r[field]) for r in jobs if r.get(field)]
        output.append(dict(stage=phase,scope="all linked physical decoder receipts",rows_with_timing=len(values),
            n_request_rows=len(source),recorded_seconds=sum(values),
            recorded_unit=f"sum of job wall seconds, {detail}" ,GPU_device_hours=None,CPU_core_hours=None,DFT_node_hours=None))
    output.append(dict(stage="DFT",scope="P11 new execution",rows_with_timing=0,recorded_seconds=0,
        recorded_unit="no P11 solver runs",GPU_device_hours=None,CPU_core_hours=None,DFT_node_hours=0))
    output.append(dict(stage="total",scope="historical plus independent validation",recorded_seconds=None,
        recorded_unit="incomplete; wall time components cannot be summed",GPU_device_hours=None,CPU_core_hours=None,DFT_node_hours=None))
    write_csv(OUT/"audit/Resource_Accounting.csv",output)

if __name__=="__main__":
    main()
