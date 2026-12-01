"""Historical compute ledger and fixed-pool, cost-capped scheduling replay."""
from collections import defaultdict
import json
import time

from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator

from classify import pair_result
from shared import OUT, csv_output, csv_rows, sha


def truth(value):
    return value=="True"


def cost(row):
    return float(row["decode_wall_seconds"])


def cohorts(rows):
    for key in dict.fromkeys(r["cohort"] for r in rows):
        yield key,[r for r in rows if r["cohort"]==key]
    yield "TOTAL",rows


def lexical_key(r):
    # The hypothesized cached workflow is scoped to the same decoder cohort and backend.
    return r["cohort"],r["decoder_backend"],r["raw_sha256"]


def class_key(r):
    return r["cohort"],r["decoder_backend"],r["E2"] or r["decode_physical_identity"]


def receipt_costs(rows):
    summary=[]
    physical=[]
    extra_rows=[]
    for cohort,pool in [*cohorts(rows),("TOTAL_BACKEND_ONLY",rows)]:
        timed=[r for r in pool if r["decode_physical_identity"]]
        distinct=list({r["decode_physical_identity"]:r for r in reversed(timed)}.values())[::-1]
        literal_seen=set()
        e1_seen=set()
        e2_seen={}
        groups={"literal":[], "E1_beyond_literal":[], "E2_beyond_literal":[], "E2_beyond_E1":[]}
        for r in distinct:
            if cohort=="TOTAL_BACKEND_ONLY":
                a=(r["decoder_backend"],r["raw_sha256"])
                b=(r["decoder_backend"],r["E1"] or r["raw_sha256"])
                c=(r["decoder_backend"],r["E2"] or r["decode_physical_identity"])
            else:
                a=lexical_key(r)
                b=(r["cohort"],r["decoder_backend"],r["E1"] or r["raw_sha256"])
                c=class_key(r)
            same=a in literal_seen
            if same:
                groups["literal"].append(r)
            else:
                if b in e1_seen:
                    groups["E1_beyond_literal"].append(r)
                if c in e2_seen:
                    groups["E2_beyond_literal"].append(r)
                    extra_rows.append({
                        "scope":cohort,"E2":r["E2"],"earliest_request":e2_seen[c]["request_id"],
                        "subsequent_request":r["request_id"],"same_E1":b in e1_seen,
                        "same_bytes":bool(r["final_cif_sha256"] and
                                     r["final_cif_sha256"]==e2_seen[c]["final_cif_sha256"]),
                        "match_E3":bool(r["E3_within_E2"] and r["E3_within_E2"]==e2_seen[c]["E3_within_E2"]),
                        "stage3_both_available":bool(r["final_cif"] and e2_seen[c]["final_cif"]),
                        "seconds_upper_bound":cost(r),"source":r["decode_physical_identity"]})
                    if b not in e1_seen:
                        groups["E2_beyond_E1"].append(r)
                e2_seen.setdefault(c,r)
            literal_seen.add(a)
            e1_seen.add(b)
        spans={r["decode_physical_identity"]:json.loads(r["timing_spans_seconds"]) for r in distinct}
        seconds=sum(map(cost,distinct))
        for typ, records in {"observed_physical":distinct,**groups}.items():
            total=sum(map(cost,records))
            stats=dict(cohort=cohort,scenario=typ,receipts=len(records),seconds=total,
                       fraction_of_observed=total/seconds if seconds else None)
            for timing in ("topological_embedding","gfnff","geometric_fit","optimizer_run","relaxer"):
                r=[spans[x["decode_physical_identity"]][timing] for x in records if timing in spans[x["decode_physical_identity"]]]
                stats[f"{timing}_n"]=len(r)
                stats[f"{timing}_seconds"]=sum(r)
            summary.append(stats)
        if cohort=="TOTAL":
            physical.extend({"decode_physical_identity":r["decode_physical_identity"],"cohort_of_first_request":r["cohort"],
                             "request_id":r["request_id"],"decoder_backend":r["decoder_backend"],
                             "decode_seconds":cost(r),**spans[r["decode_physical_identity"]]} for r in distinct)
        unique_current=[r for r in distinct if not r["decode_reuse_origin"]]
        summary.append(dict(cohort=cohort,scenario="duplicated_charges_if_replayed_per_request",receipts=len(timed)-len(distinct),
                            seconds=sum(map(cost,timed))-seconds,fraction_of_observed=(sum(map(cost,timed))-seconds)/seconds if seconds else None))
        summary.append(dict(cohort=cohort,scenario="current_pool_nonexternal_receipts",receipts=len(unique_current),
                            seconds=sum(map(cost,unique_current))))
    csv_output(OUT/"replay/physical_stage_costs.csv",physical)
    csv_output(OUT/"replay/cost_attribution.csv",summary)
    csv_output(OUT/"replay/cross_literal_E2_upper_bounds.csv",extra_rows,
               tuple(extra_rows[0]) if extra_rows else ("scope","E2","seconds_upper_bound"))


def proxy_qualified(r):
    if not all((r["cohort"]=="historical_legacy_1000",r["final_cif"],truth(r["convergence_recorded"]),
                truth(r["reference_novel"]),r["terminal_formation_energy_ml_eV_atom"],r["terminal_bandgap_alignn_eV"])):
        return False
    return (abs(float(r["terminal_formation_energy_ml_eV_atom"])-float(r["target_eform"]))<=.35 and
            abs(float(r["terminal_bandgap_alignn_eV"])-float(r["target_gap"]))<=.35)


def geometric_study(rows):
    keyed={r["request_id"]:r for r in rows}
    fit=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,comparator=ElementComparator())
    fit_unscaled=StructureMatcher(.2,.3,5,primitive_cell=True,scale=False,comparator=ElementComparator())
    records=[]
    for item in csv_rows(OUT/"equivalence/E3_within_E2_pairs.csv"):
        a,b=(keyed[item[k]] for k in ("request_a","request_b"))
        paths=(json.loads(a["stage_paths_json"]),json.loads(b["stage_paths_json"]))
        for i,(p,q) in enumerate(zip(*paths,strict=True),1):
            aa={"final_cif":p,"final_cif_sha256":sha(p)}
            bb={"final_cif":q,"final_cif_sha256":sha(q)}
            records.append({"E2":item["E2"],"stage":i,"request_a":a["request_id"],"request_b":b["request_id"],
                            "same_stage_bytes":aa["final_cif_sha256"]==bb["final_cif_sha256"],
                            "stage_a_path":p,"stage_b_path":q,**pair_result(aa,bb,fit,fit_unscaled)})
    csv_output(OUT/"equivalence/stage_geometry_pairs.csv",records,
               tuple(records[0]) if records else ("E2","stage","E3_match"))


def round_robin(rows):
    ranked=defaultdict(list)
    for r in rows:
        ranked[class_key(r)].append(r)
    groups=tuple(ranked.values())
    return [group[i] for i in range(max(map(len,groups))) for group in groups if i<len(group)]


def certify_literal_cache(rows):
    groups=defaultdict(list)
    for r in rows:
        if r["decode_physical_identity"]:
            groups[lexical_key(r)].append(r)
    allowed=set()
    evidence=[]
    for key,rs in groups.items():
        jobs={r["decode_physical_identity"] for r in rs}
        signatures={(r["reconstruction_status"],r["final_cif_sha256"],
                     r["terminal_formation_energy_ml_eV_atom"],r["terminal_bandgap_alignn_eV"],
                     r["convergence_recorded"]) for r in rs}
        safe=(len(jobs)==1 or (len(signatures)==1 and bool(rs[0]["final_cif_sha256"])))
        if safe:
            allowed.add(key)
        if len(jobs)>1:
            evidence.append(dict(cohort=key[0],backend=key[1],raw_sha256=key[2],
                                 n_requests=len(rs),n_physical_receipts=len(jobs),
                                 distinct_endpoint_signatures=len(signatures),archive_equivalence_pass=safe))
    csv_output(OUT/"replay/independent_literal_repeats.csv",evidence,
               tuple(evidence[0]) if evidence else ("cohort","raw_sha256","archive_equivalence_pass"))
    return allowed


def replay(rows):
    certified=certify_literal_cache(rows)
    summary=[]
    chosen=[]
    for cohort,pool in cohorts(rows):
        if cohort=="TOTAL":
            continue
        charged=[r for r in pool if r["decode_physical_identity"]]
        jobs={r["decode_physical_identity"]:r for r in charged}
        base_s=sum(map(cost,jobs.values()))
        for arm in ("all_requests","exact_raw_cache","E2_round_robin"):
            t=time.perf_counter()
            order=round_robin(charged) if arm=="E2_round_robin" else charged
            prep=time.perf_counter()-t
            for factor in (.25,.5,.75,1.):
                begin=time.perf_counter()
                limit=base_s*factor
                raw_cached=set()
                seen_phys=set()
                elapsed=0.
                completed=[]
                stopped=""
                for r in order:
                    pref=lexical_key(r)
                    key=r["decode_physical_identity"]
                    cache=(key in seen_phys or (pref in raw_cached and pref in certified)) if arm!="all_requests" else False
                    time_charge=0. if cache else cost(r)
                    if elapsed+time_charge>limit+1e-7:
                        stopped=r["request_id"]
                        break
                    elapsed+=time_charge
                    completed.append(r)
                    chosen.append({"cohort":cohort,"arm":arm,"budget_fraction":factor,"request_id":r["request_id"],
                                   "seconds_charged":time_charge,"CIF":bool(r["final_cif"]),
                                   "E2":r["E2"],"endpoint_sha":r["final_cif_sha256"]})
                    seen_phys.add(key)
                    raw_cached.add(pref)
                endpoints=[r for r in completed if r["final_cif"]]
                # Legacy generated_cluster_rep is the pre-existing separate matcher result.
                unique={r["legacy_structural_rep"] or r["final_cif_sha256"] for r in endpoints}
                proxy={r["legacy_structural_rep"] or r["final_cif_sha256"] for r in endpoints if proxy_qualified(r)}
                summary.append(dict(cohort=cohort,arm=arm,budget_fraction=factor,budget_seconds=limit,
                                    spent_seconds=elapsed,completed_requests=len(completed),
                                    full_endpoint_requests=len(endpoints),unique_byte_cifs=len({r["final_cif_sha256"] for r in endpoints}),
                                    observed_unique_key_count=len(unique),
                                    uniqueness_key="archived legacy structure representative" if cohort.startswith("historical") else "CIF SHA256",
                                    unique_E3_inside_E2=len({r["E3_within_E2"] for r in endpoints}),
                                    unique_with_archived_reference_novelty=len({r["legacy_structural_rep"] or r["final_cif_sha256"]
                                                                             for r in endpoints if truth(r["reference_novel"])}),
                                    legacy_qualified_proxy_unique=len(proxy) if cohort.startswith("historical") else None,
                                    independently_qualified="UNAVAILABLE",historical_work_assumed=True,
                                    unspent_seconds=max(0.,limit-elapsed),stopped_request=stopped,algorithm_overhead_s=prep+time.perf_counter()-begin))
    csv_output(OUT/"replay/EqualBudget_Replay.csv",summary)
    csv_output(OUT/"replay/Replay_Selected_Request_IDs.csv",chosen)


def main():
    rows=csv_rows(OUT/"equivalence/request_endpoint_classes.csv")
    assert len(rows)==5200
    receipt_costs(rows)
    geometric_study(rows)
    replay(rows)


if __name__=="__main__":
    main()
