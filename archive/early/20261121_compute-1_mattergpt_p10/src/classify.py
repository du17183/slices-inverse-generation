"""Assign E1/E2 classes and audit archived terminal CIFs within E2."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import time
import warnings

from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
from pymatgen.core import Structure
from slices.core import SLICES

from audit_mapping import valid_graph
from shared import OUT, csv_output, csv_rows, literal_hash, read_json, write_json
from voltage_graph import equivalent


@lru_cache(maxsize=None)
def structure(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Structure.from_file(path)


def pair_result(a,b,matcher,no_scale):
    if a["final_cif_sha256"]==b["final_cif_sha256"]:
        return {"E3_match":True,"scale_false_match":True,"RMS_norm":0.,"max_norm":0.,"volume_A3_atom_abs_diff":0.}
    s,t=structure(a["final_cif"]),structure(b["final_cif"])
    ab=matcher.get_rms_dist(s,t)
    # A matcher may be directional at a tolerance boundary. Require both directions.
    ba=matcher.get_rms_dist(t,s)
    strict=(ab is not None and ba is not None)
    return {"E3_match":strict,
            "scale_false_match":bool(no_scale.fit(s,t) and no_scale.fit(t,s)),
            "RMS_norm":max(float(ab[0]),float(ba[0])) if strict else None,
            "max_norm":max(float(ab[1]),float(ba[1])) if strict else None,
            "volume_A3_atom_abs_diff":abs(s.volume/len(s)-t.volume/len(t))}


def main():
    assert read_json(OUT/"equivalence/correctness_summary.json")["status"]=="PASS"
    assert not any(r["phase"]=="endpoint_link" for r in csv_rows(OUT/"audit/failed_checks.csv"))
    started=time.perf_counter()
    all_rows=csv_rows(OUT/"Request_Endpoint_Mapping.csv")
    assert len(all_rows)==5200
    reps=defaultdict(list)
    graph_cache={}
    text_cache={}
    comparisons=[]
    rows=[]
    native=SLICES.__new__(SLICES)
    n_class=0
    graph_errors=[]
    e1_time=e2_time=0.
    for r in all_rows:
        rid,norm=r["request_id"],r["whitespace_normalized"]
        if norm in text_cache:
            rows.append({**text_cache[norm],"request_id":rid})
            continue
        info={"request_id":rid,"canonical_slices":"","E1":"","E2":"","E2_scope":"","bucket":""}
        if not r["raw_graph_nodes"]:
            text_cache[norm]=info
            rows.append(info)
            continue
        t1=time.perf_counter()
        try:
            canonical=native.get_canonical_SLICES(norm)
            info.update(E1="E1_"+literal_hash(canonical)[:20],canonical_slices=canonical)
        except (ValueError,IndexError,KeyError,RuntimeError,TypeError) as e:
            graph_errors.append({"request_id":rid,"phase":"E1","error":f"{type(e).__name__}: {e}"})
        e1_time+=time.perf_counter()-t1
        t2=time.perf_counter()
        _,g=valid_graph(norm)
        info["bucket"]=repr(g.bucket)
        if g in graph_cache:
            info["E2"],info["E2_scope"]=graph_cache[g]
        else:
            uncertain=False
            for other,key,rep in reps[g.bucket]:
                result=equivalent(g,other)
                comparisons.append({"request_id":rid,"reference":rep,"candidate_E2":key,"verdict":result.verdict,
                                    "node_maps":result.node_maps,"anchor_trials":result.candidates,
                                    "node_mapping":repr(result.node_map),"candidate_anchors":repr(result.basis_a),
                                    "reference_anchors":repr(result.basis_b)})
                if result.verdict=="EQUAL":
                    info["E2"],info["E2_scope"]=key,"EXACT_PROVEN"
                    break
                uncertain = uncertain or result.verdict=="UNKNOWN"
            else:
                n_class+=1
                info["E2"]=f"E2_{n_class:05d}"
                info["E2_scope"]="UNKNOWN_VS_PRIOR" if uncertain else "EXACT_PROVEN"
                reps[g.bucket].append((g,info["E2"],rid))
            graph_cache[g]=(info["E2"],info["E2_scope"])
        e2_time+=time.perf_counter()-t2
        text_cache[norm]=info
        rows.append(info)
    csv_output(OUT/"equivalence/request_classes.csv",rows)
    csv_output(OUT/"equivalence/E2_comparison_log.csv",comparisons,
               fields=tuple(comparisons[0]) if comparisons else ("request_id","reference","verdict"))
    csv_output(OUT/"equivalence/normalizer_errors.csv",graph_errors,("request_id","phase","error"))
    matrix=defaultdict(set)
    for r in rows:
        if r["E1"]:
            matrix[r["E1"]].add(r["E2"])
    stage={"graph_parsed":sum(bool(r["E2"]) for r in rows),"e1_normalized":sum(bool(r["E1"]) for r in rows),
           "global_unique_buckets":len(reps),"unique_graph_representations":len(graph_cache),
           "pair_calls":len(comparisons),"comparisons":dict(Counter(r["verdict"] for r in comparisons)),
           "e1_keys_spanning_multiple_e2":sum(len(k)>1 for k in matrix.values()),
           "unique_norms":len(text_cache),"e1_seconds":e1_time,"e2_seconds":e2_time,
           "classification_elapsed":time.perf_counter()-started}
    study=defaultdict(list)
    linked=[]
    for r,entry in zip(all_rows,rows,strict=True):
        assert r["request_id"]==entry["request_id"]
        joined={**r,**entry}
        linked.append(joined)
        if entry["E2"]:
            study[entry["E2"]].append(joined)
    t3=time.perf_counter()
    matcher=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,attempt_supercell=False,comparator=ElementComparator())
    no_scale=StructureMatcher(.2,.3,5,primitive_cell=True,scale=False,attempt_supercell=False,comparator=ElementComparator())
    paired=[]
    results=[]
    clusters=[]
    for key,rs in study.items():
        unique_by_sha={}
        for r in rs:
            if r["final_cif_sha256"]:
                unique_by_sha.setdefault(r["final_cif_sha256"],r)
        cases=list(unique_by_sha.values())
        table={}
        for a,b in combinations(cases,2):
            pair=(a["final_cif_sha256"],b["final_cif_sha256"])
            row=dict(E2=key,request_a=a["request_id"],request_b=b["request_id"],
                     endpoint_sha_a=pair[0],endpoint_sha_b=pair[1],
                     separate_decoder_receipts=a["decode_physical_identity"]!=b["decode_physical_identity"],
                     separate_raw_slices=a["raw_sha256"]!=b["raw_sha256"],
                     same_E1=a["E1"]==b["E1"],same_space_group_hint=a["raw_graph_space_group"]==b["raw_graph_space_group"],
                     formation_ml_abs_diff_eV_atom=abs(float(a["terminal_formation_energy_ml_eV_atom"])-float(b["terminal_formation_energy_ml_eV_atom"]))
                        if a["terminal_formation_energy_ml_eV_atom"] and b["terminal_formation_energy_ml_eV_atom"] and a["decoder_backend"]==b["decoder_backend"] else None,
                     **pair_result(a,b,matcher,no_scale))
            paired.append(row)
            table[frozenset(pair)]=row["E3_match"]
        e3=[]
        for r in cases:
            digest=r["final_cif_sha256"]
            for cluster in e3:
                if all(table[frozenset((digest,existing))] for existing in cluster):
                    cluster.append(digest)
                    break
            else:
                e3.append([digest])
        keys={d:f"{key}_E3_{i:02}" for i,cluster in enumerate(e3,1) for d in cluster}
        for r in rs:
            r["E3_within_E2"]=keys.get(r["final_cif_sha256"],"")
        for cluster in e3:
            clusters.append(dict(E2=key,E3=keys[cluster[0]],distinct_cif_bytes=len(cluster),
                                 request_count=sum(r["final_cif_sha256"] in cluster for r in rs),
                                 sample_endpoint=unique_by_sha[cluster[0]]["request_id"]))
        results.append(dict(E2=key,requests=len(rs),literal_hashes=len({r["raw_sha256"] for r in rs}),
                canonical_E1_keys=len({r["E1"] for r in rs if r["E1"]}),
                distinct_space_group_hints=len({r["raw_graph_space_group"] for r in rs}),
                endpoint_requests=sum(bool(r["final_cif_sha256"]) for r in rs),
                distinct_cif_sha=len(cases),E3_clusters=len(e3),
                observed_physical_receipts=len({r["decode_physical_identity"] for r in rs if r["decode_physical_identity"]}),
                cohorts=";".join(sorted({r["cohort"] for r in rs}))))
    stage.update(e3_seconds=time.perf_counter()-t3,
                 e3_pair_checks=len(paired),e3_pair_matches=sum(r["E3_match"] for r in paired),
                 e3_pair_scale_false_matches=sum(r["scale_false_match"] for r in paired),
                 e3_clusters=len(clusters),e2_classes=len(results),
                 e2_multi_literal=sum(r["literal_hashes"]>1 for r in results),
                 e2_multi_e1=sum(r["canonical_E1_keys"]>1 for r in results),
                 e2_with_distinct_3d=sum(r["E3_clusters"]>1 for r in results),
                 e2_with_at_least_two_byte_endpoints=sum(r["distinct_cif_sha"]>1 for r in results))
    csv_output(OUT/"equivalence/E2_classes.csv",results)
    csv_output(OUT/"equivalence/E3_within_E2_pairs.csv",paired,tuple(paired[0]) if paired else ("E2","E3_match"))
    csv_output(OUT/"equivalence/E3_clusters.csv",clusters)
    csv_output(OUT/"equivalence/request_endpoint_classes.csv",linked)
    write_json(OUT/"equivalence/summary.json",stage)
    print(stage,flush=True)


if __name__=="__main__":
    main()
