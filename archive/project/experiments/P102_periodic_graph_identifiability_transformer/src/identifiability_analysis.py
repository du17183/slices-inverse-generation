"""Restore frozen SLICES/structure links. Neither parser calls nor this script reconstruct CIF."""
from collections import Counter
from functools import lru_cache

from common102 import *
from periodic_graph_analysis import graph_features,parse


@lru_cache(maxsize=50000)
def facts(text):
    if not text:return dict(parse_status="NO_INPUT")
    try:
        e,g=parse(text)
    except ValueError as exc:
        return dict(parse_status="LEXICAL_REJECTED",parse_error=str(exc))
    return dict(parse_status="EDGES_RESTORED",**graph_features(e,g))

def stable_fold(group):
    u=int(digest(f"P102-predeclared-v1:{group}")[:8],16)/2**32
    return "train" if u<.60 else "validation" if u<.80 else "test"

def metadata(row):
    out=facts(row["raw"])
    row.update(out)
    group=out.get("composition_group")
    row["split"]=stable_fold(group) if group else None
    if row["native"] is True:
        assert group,row["sample_id"]
    row["identifiability_geometry"]="INSUFFICIENT_OBSERVATION" if group else "UNKNOWN"
    row["relative_subspace_state"]=("UNDERDETERMINED" if row["k"]>1 else "NO_INTERCOMPONENT_MODE") if group else "UNKNOWN"
    row["archived_unique_cif"]=row["status"]=="UNIQUE_CIF"
    row["archived_geometry_pass"]=row["archived_unique_cif"] if row["cif_written"] else None
    return row

def historical(files):
    a=auth(96,"data/P96_historical_8100_results.csv")
    files.add(a)
    for q in rows(a):
        ref=Path(q["source_worker_receipt"])
        src=read(ref)
        raw=src["slices"]
        assert src["sample_id"]==q["id"] and src["request_id"]==q["request"] and digest(raw)==q["input_sha256"]
        ep=src.get("eos_prefix_legal")
        yield metadata(dict(cohort="P"+q["edition"],sample_id=q["id"],request=q["request"],seed=int(q["seed"]),arm=q["arm"],case=q["case"],
           raw=raw,raw_sha256=q["input_sha256"],native=truth(q["native"]),status=q["status"],cif=q["cif"] or None,
           cif_sha256=q["cif_sha256"] or None,cif_written=truth(q["geometry_endpoint"]),ref_common=q["ref_common"] or None,
           ref_unresolved="common" in q["ref_unknown"],backend_e3_representative=truth(q["unique"]),
           e2_class=q["e2_group"],structure_association=json.loads(q["assoc"] or "[]"),source=str(ref),source_sha256=sha(ref),
           graph_certificate=q["graph_sha"],eos_prefix_legal=ep))

def p101(files):
    refs=sorted((P[101]/"data/analysis").glob("*_requests.json"))
    assert len(refs)==15
    for f in refs:
        auth(101,str(f.relative_to(P[101])))
        files.add(f)
        h=sha(f)
        for q in read(f):
            raw=q["raw"]
            assert digest(raw)==q["input_sha256"]
            yield metadata(dict(cohort="P101",sample_id=q["sample_id"],request=q["request_id"],seed=q["seed"],arm=q["arm"],case=q["case"],
               raw=raw,raw_sha256=q["input_sha256"],native=q["graph_native"],status=q["status"],cif=q["cif"],
               cif_sha256=q["cif_sha256"],cif_written=q["cif_written"],ref_common=q.get("ref",{}).get("common"),
               ref_unresolved="common" in q["ref_unknown"],backend_e3_representative=q["unique"],
               e2_class=q["e2_group"],structure_association=q["assoc"],source=str(f),source_sha256=h,
               graph_certificate=q["graph_cert_sha256"],eos_prefix_legal=q["eos_prefix_legal"]))

def training(files):
    p=auth(81,"manifests/D20000_rows.json")
    f=auth(100,"manifests/vocabulary.json")
    evidence=auth(81,"manifests/P81_supervised_data_manifest.csv")
    files.update((p,f,evidence))
    associations={}
    for r in rows(evidence):
        associations.setdefault(r["structure_identity"],[]).append(r)
    words={i:w for w,i in read(f).items()}
    a=[]
    for q in read(p):
        all_words=[words[i] for i in q["ids"]]
        assert all_words[0]==">" and all_words[-1]=="<"
        t=" ".join(all_words[1:-1])
        out=facts(t)
        assert out.get("n")==q["nodes"],(q["group"],out)
        source=associations.get(q["group"],[])
        candidates=sorted({r["original_cif_sha256"] for r in source if r["original_cif_sha256"]})
        a.append(dict(sample_id=q["group"],raw=t,raw_sha256=digest(t),cif_sha256=q.get("cif_sha256"),
                      source_cif_sha256_candidates=candidates,holdback="NOT_USED_FOR_BASELINE",
                      label="INSUFFICIENT_OBSERVATION",**out))
    assert len(a)==len({r["sample_id"] for r in a})==20000
    return a

def main():
    files=set()
    t=training(files)
    comp={q["composition_group"] for q in t}
    raw={q["raw_sha256"] for q in t}
    cifs={q["cif_sha256"] for q in t if q["cif_sha256"]}|{h for q in t for h in q["source_cif_sha256_candidates"]}
    result=[*historical(files),*p101(files)]
    assert Counter(q["cohort"] for q in result)=={"P92":2100,"P93":6000,"P101":7500}
    assert len({q["sample_id"] for q in result})==len(result)
    index_by_sha={}
    for q in result:
        g=q.get("composition_group")
        c=q["cif_sha256"]
        if c and g:
            previous=index_by_sha.setdefault(c,q["split"])
            assert previous==q["split"],q["sample_id"]
        q["training_exposure_D20000"]=("EXACT_CIF" if c and c in cifs else "EXACT_SLICES" if q["raw_sha256"] in raw
            else "SAME_COMPOSITION_ONLY" if g in comp else "OUTSIDE_D20000_COMPOSITION" if g else "UNKNOWN")
        q["train_exposure_all_sources"]="UNKNOWN_UNLESS_EXACT_D20000_WITNESS"
    pairs=[{k:r[k] for k in ("cohort","sample_id","request","seed","arm","case","split","native","status",
            "training_exposure_D20000","raw_sha256","cif_sha256","source","source_sha256")}|
            {"composition_group":r.get("composition_group"),"p96_e2_class":r["e2_class"]} for r in result]
    csvout(M/"P102_structure_split_manifest.csv",pairs)
    for name,jobs in (("P96_P92", [r for r in result if r["cohort"]=="P92"]),
                      ("P96_P93", [r for r in result if r["cohort"]=="P93"]),
                      ("P101", [r for r in result if r["cohort"]=="P101"]),("D20000",t)):
        with (D/(name+".jsonl")).open("w") as stream:
            for r in jobs:
                stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
        print(name,len(jobs),Counter(r["parse_status"] for r in jobs),flush=True)
    static={
      73:("reports/P73_final_decision.md","reports/P73_per_request_failure_attribution.csv","reports/P73_cpu_verifier_results.md"),
      74:("reports/P74_final_decision.md","connectivity/disconnected_145.csv","src/matrix74.py"),
      75:("reports/P75_final_decision.md","src/component_reconstructor.py","reports/P75_EOS_contract_audit.md"),
      93:("reports/P93_final_decision.md",),
      96:("reports/P96_final_decision.md","reports/P96_component_aware_reconstruction.md","reports/P96_disconnected_199_reconstruction.md",
          "reports/P96_matrix_dimension_repair.md","reports/P96_historical_model_re_evaluation.md","reports/P96_backend_regression.md",
          "src/matrix_solver.py","src/reconstruction_backend.py","src/component_reconstructor.py","src/distance_geometry.py","src/geometry_constraints.py",
          "reports/P96_component_family_results.csv","reports/P96_matrix_regression_results.csv","reports/P96_48_case_regression.csv",
          "manifests/P96_disconnected_199_manifest.csv","manifests/P96_48_regression_manifest.csv"),
      101:("reports/P101_final_decision.md","reports/P101_per_seed_results.csv")}
    for n,relatives in static.items():
        files.update(auth(n,p) for p in relatives)
    files.update((ROOT/"p15_20261122/src/constraints.py",P[30]/"src/mask30.py",P[30]/"src/sample30.py"))
    full=[dict(path=str(f),sha256=sha(f),type="cohort_or_source") for f in sorted(files)]
    for r in result:
        if r["cohort"]!="P101":
            full.append(dict(path=r["source"],sha256=r["source_sha256"],type="P96_historical_original_SLICES_receipt"))
    csvout(M/"P102_historical_data_manifest.csv",full)

if __name__=="__main__":
    main()
