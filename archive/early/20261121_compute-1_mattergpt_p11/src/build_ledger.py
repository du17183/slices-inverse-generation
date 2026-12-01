"""Keep all historical requests and separate candidate labels from database hints."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import statistics

from common import BASE,OUT,P10,load_csv,write_csv,write_json,yes,sha


def candidates_from_sources():
    legacy=BASE/"results/baseline/decode_results.csv"
    ph16=BASE/"p16_20261120/results/p16/C_eval/request_outcomes.csv"
    ph17=BASE/"p17_20261120/results/p17/A_eval/request_outcomes.csv"
    return {name:{r["candidate_id"]:r for r in load_csv(p)}
            for name,p in (("historical_legacy_1000",legacy),("p16_C_eval",ph16),("p17_A_eval",ph17))}


def q0_record(r,source):
    if r["cohort"]=="historical_legacy_1000":
        keys=("strict_syntax","strict_graph","native_gate")
    else:
        keys=("grammar","node_coverage_valid","audited_graph_valid","duplicate_edge_valid",
              "completed_generation","patched_graph_valid")
    return bool(r["E2"] and all(yes(source[k]) for k in keys)),"+".join(keys)


def finite(value):
    return value not in (None,"") and math.isfinite(float(value))


def both_proxy_hits(r):
    a,b=r["terminal_formation_energy_ml_eV_atom"],r["terminal_bandgap_alignn_eV"]
    if not finite(a) or not finite(b):
        return None
    return abs(float(a)-float(r["target_eform"]))<=.35 and abs(float(b)-float(r["target_gap"]))<=.35


def record_sources():
    rows=load_csv(OUT/"audit/Matched_Reference_Calculations.csv")
    assoc={r["ref_cif_idx"]:r for r in load_csv(OUT/"audit/Native_Mini_Lineage.csv")}
    for r in rows:
        if r["source"]=="official_raw_mini":
            link=assoc[r["ref_cif_idx"]]
            if link["material_id"]:
                r["source_id"]=link["material_id"]
                r["source_hull_eV_atom"]=link["rows_with_hull_value"]
                r["modality"]="known database structure, two-label & tight geometry identity validated within official mini"
    write_csv(OUT/"audit/Reference_Calculation_Records.csv",rows)
    return rows


def main():
    rsrc=candidates_from_sources()
    old_rows=load_csv(P10/"equivalence/request_endpoint_classes.csv")
    geo={x["CIF_ID"]:x for x in load_csv(OUT/"structures/Structure_Deduplication.csv")}
    reference=record_sources()
    by_cif=defaultdict(list)
    for row in reference:
        by_cif[row["CIF_ID"]].append(row)
    novelty=load_csv(OUT/"structures/Novelty_Classification.csv")
    for r in novelty:
        db_pairs=by_cif[r["CIF_ID"]]
        is_known=any(yes(d["strict"]) and (d["source"]=="MatterGen_MP2020_structure_snapshot" or
                        (d["source"]=="official_raw_mini" and d["source_id"].startswith("mp-"))) for d in db_pairs)
        r["public_any_source_strict"]=str(is_known)
        if r["category"] not in ("A","B") and is_known:
            r["category"]="B"
        r["near_only_geometric_variant"]=str(r["category"]=="C")
        r["strict_public_ids"]=";".join(sorted({d["source_id"] for d in db_pairs
                          if yes(d["strict"]) and d["source_id"] and not d["source_id"].isdigit()}))
    write_csv(OUT/"structures/Novelty_Classification.csv",novelty)
    nov={r["CIF_ID"]:r for r in novelty}
    groups=defaultdict(list)
    for r in novelty:
        groups[r["strict_structure_id"]].append(r)
    policy={"A":0,"B":1,"C":2,"D":3,"E":4}
    class_nov={k:min(v,key=lambda r:policy[r["category"]])["category"] for k,v in groups.items()}
    master=[]
    for r in old_rows:
        source=rsrc[r["cohort"]][r["candidate_id"]]
        x=geo.get(r["final_cif_sha256"],{})
        novelty=nov.get(r["final_cif_sha256"],{})
        q0,gate=q0_record(r,source)
        archived_full=bool(r["final_cif"])
        q1=q0 and archived_full
        finite_formation=finite(r["terminal_formation_energy_ml_eV_atom"])
        gap=finite(r["terminal_bandgap_alignn_eV"])
        q2_ok=q1 and yes(r["convergence_recorded"]) and finite_formation and not yes(x.get("has_neighbor_lt_half_angstrom"))
        st=x.get("strict_structure_id","")
        cm=(r["cohort"] in novelty.get("same_model_train_cohorts","").split(";")) if archived_full else None
        prop_hit=both_proxy_hits(r)
        master.append({
             **r,"CIF_ID":r["final_cif_sha256"],"Independent_Structure_ID":st,
             "near_structure_id":x.get("near_structure_id"),"target_assignment":"historical request",
             "observed_nsites":x.get("nsites"),"reduced_formula":x.get("reduced_formula"),
             "actual_crystal_system":x.get("crystal_system"),"actual_space_group":x.get("space_group_id"),
             "geometry_fingerprint":x.get("fingerprint_niggli_sha256"),
             "transition_metal":x.get("transition_metal"),"f_block":x.get("f_block"),
             "high_Z":x.get("high_Z"),"chemical_system":x.get("chemical_system"),"elements":x.get("elements"),
             "has_neighbor_lt_half_angstrom":x.get("has_neighbor_lt_half_angstrom"),
             "meta_for_training_leakage":cm,"novelty_category_on_CIF":novelty.get("category"),
             "novelty_category_on_structure":class_nov.get(st),"reference_strict_ids":novelty.get("strict_public_ids"),
             "formation_source_level":"L2" if finite_formation else "L0",
             "gap_source_level":"L1" if gap else "L0",
             "DFT_formation_energy_eV_atom":"","DFT_formation_source_level":"L0",
             "DFT_gap_eV":"","DFT_gap_source_level":"L0","DFT_E_hull_eV_atom":"","stability_level":"L0",
             "legacy_proxy_dual_hit":prop_hit,"archived_full_endpoint":archived_full,
             "Q0":q0,"Q0_historical_requirements":gate,"Q1":q1,"Q2":q2_ok,
             "Q2_scope":"engineering MLIP-screened; no hull",
             "Q3":"UNASSESSED_MISSING_L3","Q4":"UNASSESSED_MISSING_HULL",
             "qualification_failure_reason":("Q2_GEOMETRIC_OR_RELAXATION_OR_STRICT" if archived_full and not q2_ok
                                              else "NO_COMPLETE_ENDPOINT" if not archived_full else ""),
             "total_compute_status":"INCOMPLETE_NO_RESOURCE_HOURS"})
    assert sum(r["archived_full_endpoint"] for r in master)==3832
    write_csv(OUT/"audit/Candidate_Master_Table.csv",master)
    joined=[]
    job=load_csv(P10/"replay/physical_stage_costs.csv")
    for r in job:
        joined.append({"kind":"historical_MLIP_decode","workflow_evidence":"L2 if final valid, not DFT","transfer_qualified_L3":False,**r})
    for r in master:
        if r["gap_source_level"]=="L1":
            joined.append(dict(kind="historical_JARVIS_ALIGNN",workflow_evidence="L1",
                 request_id=r["request_id"],CIF_ID=r["CIF_ID"],prediction_eV=r["terminal_bandgap_alignn_eV"],transfer_qualified_L3=False))
        if r["p9_bandgap_prediction"]:
            joined.append(dict(kind="historical_P9_composition",workflow_evidence="L1",
                 request_id=r["request_id"],CIF_ID=r["CIF_ID"],prediction_eV=r["p9_bandgap_prediction"],
                 p9_formation_prediction=r["p9_formation_prediction"],transfer_qualified_L3=False))
    for r in reference:
        joined.append({"kind":"reference_database_overlap","workflow_evidence":"computed reference with insufficient candidate transfer trace",
                       "transfer_qualified_L3":False,**r})
    sources=Path(OUT/"audit/named_calculation_files.txt").read_text().splitlines()
    named=[]
    for source_path in sources:
        path=Path(source_path)
        item={"path":str(path),"size":path.stat().st_size,"sha256":sha(path),"classification":"name inventory only"}
        if path.name.endswith("_prefix_first_original_entry.json"):
            import json
            from pymatgen.core import Structure
            obj=json.loads(path.read_text())
            st=Structure.from_dict(obj["structure"])
            data=obj["data"]
            item.update(formula=st.composition.reduced_formula,classification="public Alexandria reference sample",
                        public_id=data.get("mat_id"),bandgap_ev=data.get("band_gap_ind"),eform_eV_atom=data.get("e_form"),
                        matching_candidate_CIF_formulas=sum(d["reduced_formula"]==st.composition.reduced_formula for d in geo.values()))
        named.append(item)
        joined.append(dict(kind="named_file_audit",workflow_evidence="reference metadata only",transfer_qualified_L3=False,**item))
    write_csv(OUT/"audit/Historical_Calculation_Records.csv",joined)
    write_csv(OUT/"audit/Named_Calculation_File_Audit.csv",named)
    aggregate=[]
    factors=defaultdict(list)
    for r in master:
        key=(r["cohort"],r["checkpoint_sha256"],r["arm"],r["target_eform"],r["target_gap"])
        factors[key].append(r)
    for (cohort,model,arm,ef,eg),r in sorted(factors.items()):
        fe=[float(x["terminal_formation_energy_ml_eV_atom"]) for x in r if x["formation_source_level"]=="L2"]
        gp=[float(x["terminal_bandgap_alignn_eV"]) for x in r if x["gap_source_level"]=="L1"]
        aggregate.append(dict(cohort=cohort,checkpoint_sha256=model,arm=arm,target_ef=ef,target_eg=eg,
            requests=len(r),Q0=sum(x["Q0"] for x in r),archived_full=sum(x["archived_full_endpoint"] for x in r),
            Q1=sum(x["Q1"] for x in r),Q2=sum(x["Q2"] for x in r),Q3_certified_count=0,Q4_certified_count=0,
            Q3_unknown=len(r),Q4_unknown=len(r),
            distinct_archive_strict_structures=len({x["Independent_Structure_ID"] for x in r if x["Independent_Structure_ID"]}),
            same_checkpoint_train_overlap_requests=sum(x["meta_for_training_leakage"] is True for x in r),
            L2_eform_n=len(fe),MLIP_eform_mean=statistics.mean(fe) if fe else None,
            MLIP_eform_median=statistics.median(fe) if fe else None,
            L1_bandgap_n=len(gp),ALIGNN_gap_mean=statistics.mean(gp) if gp else None,
            ALIGNN_gap_median=statistics.median(gp) if gp else None,
            proxy_joint_hits=sum(x["legacy_proxy_dual_hit"] is True for x in r),
            proxy_dual_measured=sum(x["legacy_proxy_dual_hit"] is not None for x in r),
            DFT_joint_hit_rate=None,DFT_distribution_unknown=True))
    write_csv(OUT/"mattergpt/Historical_Condition_Results.csv",aggregate)
    levels={q:sum(r[q] is True for r in master) for q in ("Q0","Q1","Q2")}
    levels.update(Q3_certified=0,Q4_certified=0,Q3_no_independent_evidence=5200,Q4_no_independent_evidence=5200)
    stats={"requests":len(master),"strict_cif_independent_structures":len(groups),
           "archived_endpoints":sum(r["archived_full_endpoint"] for r in master),
           "class_novelty":dict(Counter(class_nov.values())),"cif_novelty":dict(Counter(r["category"] for r in nov.values())),
           "physical_receipts":len(job),"mlip_task_wall_seconds_nonparallel":sum(float(x["decode_seconds"]) for x in job),
           "B_formation_L2":sum(r["formation_source_level"]=="L2" for r in master),"C_gap_L1":sum(r["gap_source_level"]=="L1" for r in master),
           "candidate_DFT_labels_L3":0,"candidate_experimental_labels_L4":0,
           "public_pairs":len(reference),"public_pairs_strict":sum(yes(r["strict"]) for r in reference),
           "reference_sources":dict(Counter(x["source"] for x in reference)),
           "strict_reference_hit_cif":len({x["CIF_ID"] for x in reference if yes(x["strict"])}),
           "calculation_record_kinds":dict(Counter(x["kind"] for x in joined)),
           "pipeline_evidence_counts":levels,"no_hardware_resource_hours_inferred":True}
    write_json(OUT/"audit/ledger_summary.json",stats)
    print(stats,flush=True)

if __name__=="__main__":
    main()
