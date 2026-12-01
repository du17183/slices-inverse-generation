"""Verify recorded request → decoder job → complete endpoint links."""
import json
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from pymatgen.core import Composition, Structure

from periodic_graph_validator import parse_text
from shared import BASE, OUT, P9, csv_output, csv_rows, json_rows, literal_hash, read_json, row_index, sha, write_json
from voltage_graph import Graph


@lru_cache(maxsize=None)
def cif_identity(path):
    path=Path(path)
    digest=sha(path)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        structure=Structure.from_file(path)
    return digest, len(structure), structure.composition.reduced_formula, len(observed)


def valid_graph(raw):
    text=" ".join(raw.split())
    record=parse_text(text)
    return record,Graph.from_edges(record.symbols,record.edges)


def flag(value):
    return value in (True,"True","1",1,"true")


def all_stages(d):
    files=d.get("structures",[]) if d else []
    return [str(Path(p)) for p in files]


def input_manifest(path):
    return {line.split(maxsplit=1)[1]:line.split(maxsplit=1)[0] for line in path.read_text().splitlines()}


def main():
    files=set()
    def use(path,reader):
        files.add(path)
        return reader(path)
    historical=use(P9/"reconstruction/available_reconstruction_records.csv",csv_rows)
    p9={(r["cohort"],r["candidate_id"]):r for r in historical}
    assert len(p9)==len(historical)==5200
    legacy=BASE/"results/baseline"
    dirs={"historical_legacy_1000":legacy,
          "p16_C_eval":BASE/"p16_20261120/results/p16/C_eval",
          "p17_A_eval":BASE/"p17_20261120/results/p17/A_eval"}
    p16=dirs["p16_C_eval"]
    p17=dirs["p17_A_eval"]
    p16_manifest=use(BASE/"p16_20261120/FILES_SHA256SUMS",input_manifest)
    p17_manifest=use(BASE/"p17_20261120/FILES_SHA256SUMS",input_manifest)
    verify_p17=use(p17/"matched_frozen_decoder_receipts.jsonl",json_rows)
    matched_receipts=row_index(verify_p17,"candidate_id")
    cache_origins={}
    for phase in ("B","C"):
        path=BASE/f"p16_20261120/results/p16/{phase}_eval/decode/decode_progress.jsonl"
        rows=use(path,json_rows)
        assert sha(path)==p16_manifest[str(path.relative_to(BASE/"p16_20261120"))]
        for r in rows:
            if r["candidate_id"] in matched_receipts and r==matched_receipts[r["candidate_id"]]:
                cache_origins.setdefault(r["candidate_id"],str(path))
    assert cache_origins.keys()==matched_receipts.keys()
    models=row_index(use(P9/"audit/local_checkpoints.json",read_json),"id")
    gap={r["candidate_id"]:r for r in use(legacy/"bandgap_proxy/predictions.jsonl",json_rows)
         if r["scope"]=="generated_endpoint"}
    novel=row_index(use(legacy/"structure_quality/structure_novelty.csv",csv_rows),"candidate_id")
    p9_pred=row_index(use(P9/"reconstruction/generated_proxy_predictions.csv",csv_rows),"candidate_id")
    maps,quality,errors,stages=[],[],[],[]
    for cohort,folder in dirs.items():
        is_legacy=folder==legacy
        origin=legacy/"decode_all/decode_progress.jsonl" if is_legacy else folder/"decode/decode_progress.jsonl"
        outcomes=use(legacy/"decode_results.csv" if is_legacy else folder/"request_outcomes.csv",csv_rows)
        receipt=row_index(use(origin,json_rows),"candidate_id")
        if is_legacy:
            paths=[legacy/"generated_candidates.jsonl"]
            jobs={}
        else:
            source=folder.parent/("C_samples" if folder==p16 else "A_samples")
            paths=sorted(source.glob("seed_*/sample_progress.jsonl"))
            jobs=row_index(use(folder/"decode_jobs.json",read_json),"candidate_id")
            assert jobs.keys()==receipt.keys()
            manifest,root=(p16_manifest,BASE/"p16_20261120") if folder==p16 else (p17_manifest,BASE/"p17_20261120")
            for f in [origin,folder/"decode_jobs.json",folder/"request_outcomes.csv",*paths]:
                assert sha(f)==manifest[str(f.relative_to(root))],f
        source_by_id={}
        for path in paths:
            for row in use(path,json_rows):
                identifier=row["candidate_id"]
                assert identifier not in source_by_id,identifier
                source_by_id[identifier]=(path,row)
        assert {r["candidate_id"] for r in outcomes}==source_by_id.keys()
        assert len(outcomes)==len(source_by_id)
        for seq,row in enumerate(outcomes):
            candidate=row["candidate_id"]
            path,raw=source_by_id[candidate]
            key=cohort+"/"+candidate
            reference=p9[cohort,candidate]
            original=raw["SLICES"]
            assert original==row["SLICES"],key
            norm=" ".join(original.split())
            for attr in ("target_eform","target_bandgap"):
                assert float(raw[attr])==float(row[attr]),(key,attr)
            assert raw["crystal_system"]==row["crystal_system"],key
            decoder_id=candidate if is_legacy else row["decode_id"]
            dec=receipt.get(decoder_id)
            if is_legacy:
                assert dec is not None and dec["decode_status"]==row["decode_status"],key
            elif decoder_id:
                assert decoder_id==literal_hash(original)[:20] and jobs[decoder_id]["SLICES"]==original,key
                assert dec is not None and dec["decode_status"]==row["decode_status"],key
            else:
                assert row["decode_status"]=="GATE_OR_BUDGET_REJECTED",key
            raw_seed=raw["seed"] if is_legacy else raw["sampling_seed"]
            assert int(raw_seed)==int(row["seed" if is_legacy else "sampling_seed"])==int(reference["sampling_seed"]),key
            model=models["P0_formal" if is_legacy else f"P16_seed{raw['train_seed']}"]
            full=row["decode_status"]=="FULL_STRUCTURE_RETURNED"
            assert full==flag(reference["full_endpoint"]),key
            files_for_job=all_stages(dec)
            final=files_for_job[-1] if full else ""
            if full:
                assert len(files_for_job)==3 and final==reference["stage3"],key
                if not is_legacy:
                    assert final==row["structure_path"],key
            source=cache_origins[decoder_id] if folder==p17 and decoder_id in cache_origins else str(origin)
            if source!=str(origin):
                assert dec==matched_receipts[decoder_id],key
            job_key=(source+"#"+decoder_id) if dec and dec.get("wall_seconds") is not None else ""
            ef=dec.get("eform_ml_per_atom") if dec else None
            eg=(gap[candidate].get("prediction_eV") if is_legacy else None)
            labels = (["B"] if ef is not None else [])+(["C"] if eg is not None else [])
            g=None
            try:
                parsed,g=valid_graph(original)
            except (ValueError,IndexError,KeyError,TypeError) as exc:
                errors.append({"request_id":key,"phase":"graph","error":f"{type(exc).__name__}: {exc}"})
            digest,sites,formula,warn=None,None,None,None
            cif_ok=False
            match_formula=None
            if full:
                try:
                    digest,sites,formula,warn=cif_identity(final)
                    cif_ok=True
                    if g is not None:
                        match_formula=(Composition(Counter(g.symbols)).reduced_formula==formula)
                    if not cif_ok or not match_formula:
                        errors.append({"request_id":key,"phase":"endpoint_link","error":"chemical identity could not be certified"})
                except (OSError, ValueError, TypeError) as exc:
                    errors.append({"request_id":key,"phase":"endpoint_link","error":f"{type(exc).__name__}: {exc}"})
            novelty=novel[candidate]["strictly_unseen_in_bundled"] if is_legacy else row["novel_to_train"]
            match=("True" if novelty=="False" else "False" if novelty=="True" else "")
            assert not is_legacy or (bool(novel[candidate]["matches_bundled_reference"])==(match=="True")),key
            maps.append(dict(request_id=key,candidate_id=candidate,cohort=cohort,arm=reference["arm"],raw_order=seq,
                raw_slices=original,whitespace_normalized=norm,raw_sha256=literal_hash(original),
                normalized_sha256=literal_hash(norm),sampling_seed=raw_seed,train_seed=reference["train_seed"],
                checkpoint=model["checkpoint"],checkpoint_sha256=model["sha256"],generation_source=str(path),
                generation_wall_seconds_per_request=reference["generation_seconds_per_request"],generation_timestamp="",
                target_eform=raw["target_eform"],target_gap=raw["target_bandgap"],target_crystal_system=raw["crystal_system"],
                decode_receipt_id=decoder_id,reconstruction_status=row["decode_status"],decode_receipt_source=str(origin),
                decode_physical_identity=job_key,decode_reuse_origin=source if source!=str(origin) else "",
                decoder_backend=dec.get("backend") if dec else None,decode_wall_seconds=dec.get("wall_seconds") if dec else None,
                timing_spans_seconds=json.dumps(dec.get("timings",{}),sort_keys=True) if dec else "",
                convergence_recorded=dec.get("relax_converged") if dec else None,
                final_cif=final,final_cif_sha256=digest,final_cif_sites=sites,final_cif_formula=formula,
                final_cif_parse_warnings=warn,raw_graph_nodes=len(g.symbols) if g else None,
                raw_graph_edges=len(g.edges) if g else None,raw_duplicate_undirected_edges=(len(parsed.edges)-len(g.edges)) if g else None,
                raw_graph_space_group=parsed.space_group if g else None,stage_paths_json=json.dumps(files_for_job),
                composition_match=match_formula,reference_novel=novelty,matched_historical_reference=match,
                reference_scope=reference["novelty_reference"],legacy_matched_reference_id=novel[candidate]["matches_bundled_reference"] if is_legacy else "",legacy_structural_rep=novel[candidate]["generated_cluster_rep"] if is_legacy else "",
                terminal_formation_energy_ml_eV_atom=ef,terminal_bandgap_alignn_eV=eg,
                p9_formation_prediction=p9_pred.get(candidate,{}).get("p9_eform") if is_legacy else None,
                p9_bandgap_prediction=p9_pred.get(candidate,{}).get("p9_gap") if is_legacy else None,property_evidence=";".join(labels)))
            quality.append(dict(request_id=key,cohort=cohort,RAW_STRING_AVAILABLE=bool(original.strip()),
                GRAPH_PARSE_SUCCESS=g is not None,RECONSTRUCTION_SUCCESS=full,CIF_AVAILABLE=cif_ok,
                STRUCTURE_MATCHED=(flag(match) if match!="" else ""),
                STRUCTURE_MATCHING_RESULT_AVAILABLE=match!="",LINKED_CIF_COMPOSITION_MATCH=match_formula,
                PROPERTY_LABEL_AVAILABLE=bool(labels),PROPERTY_LABEL_INDEPENDENT=False,PROPERTY_EVIDENCE=";".join(labels),
                COMPUTE_TIME_AVAILABLE=bool(job_key),GENERATION_TIME_AVAILABLE=bool(reference["generation_seconds_per_request"]),
                SEPARATE_ENDPOINT_PROP_QUANTITY=(int(ef is not None)+int(eg is not None))))
            stages.extend(dict(request_id=key,stage_position=k+1,path=p,exists=Path(p).is_file(),
                               terminal_endpoint=bool(full and p==final)) for k,p in enumerate(files_for_job))
    assert len({m["request_id"] for m in maps})==len(maps)==5200
    csv_output(OUT/"Request_Endpoint_Mapping.csv",maps)
    csv_output(OUT/"Request_Data_Quality.csv",quality)
    csv_output(OUT/"audit/request_stage_paths.csv",stages)
    csv_output(OUT/"audit/failed_checks.csv",errors,["request_id","phase","error"])
    extra_joins=[]
    inverse=defaultdict(list)
    for r in maps:
        if r["final_cif_sha256"]:
            inverse[r["final_cif_sha256"]].append(r)
    for digest,rs in sorted(inverse.items()):
        extra_joins.append(dict(cif_sha256=digest,distinct_file_count=len({r["final_cif"] for r in rs}),
                                request_count=len(rs),request_ids=json.dumps([r["request_id"] for r in rs]),
                                final_paths=json.dumps(sorted({r["final_cif"] for r in rs}))))
    csv_output(OUT/"audit/endpoint_reverse_index.csv",extra_joins)
    counts=[]
    for mode in ("TOTAL",*dirs):
        m=[r for r in maps if mode=="TOTAL" or r["cohort"]==mode]
        qs=[r for r in quality if mode=="TOTAL" or r["cohort"]==mode]
        counts.append(dict(cohort=mode,requests=len(m),requested_endpoints=sum(r["RECONSTRUCTION_SUCCESS"] for r in qs),
            **{k:sum(r[k] is True for r in qs) for k in next(iter(qs)) if k.isupper() and k not in {"PROPERTY_EVIDENCE","SEPARATE_ENDPOINT_PROP_QUANTITY"}},
            unique_raw=len({r["raw_slices"] for r in m}),
            physical_decode_receipts=len({r["decode_physical_identity"] for r in m if r["decode_physical_identity"]}),
            reused_external_receipts=len({r["decode_physical_identity"] for r in m if r["decode_reuse_origin"]}),
            unique_final_paths=len({r["final_cif"] for r in m if r["final_cif"]}),
            unique_final_cif_hashes=len({r["final_cif_sha256"] for r in m if r["final_cif_sha256"]}),
            requests_with_any_stage=sum(r["stage_paths_json"]!="[]" for r in m),
            requests_with_multiple_stage_files=sum(len(json.loads(r["stage_paths_json"]))>1 for r in m),
            multiple_final_paths_per_request=0,
            multiple_final_paths_identity_note="separate policy requests kept distinct",
            paired_historical_proxies=sum(r["SEPARATE_ENDPOINT_PROP_QUANTITY"]==2 for r in qs),
            historical_formation_proxy=sum(r["terminal_formation_energy_ml_eV_atom"] is not None for r in m),
            historical_gap_proxy=sum(r["terminal_bandgap_alignn_eV"] is not None for r in m),
            distinct_multi_request_cif_sha_groups=sum(n>1 for n in Counter(r["final_cif_sha256"] for r in m if r["final_cif_sha256"]).values()),
            requests_in_multi_request_cif_sha_groups=sum(n for n in Counter(r["final_cif_sha256"] for r in m if r["final_cif_sha256"]).values() if n>1),
            distinct_multi_request_paths=sum(n>1 for n in Counter(r["final_cif"] for r in m if r["final_cif"]).values()),
            requests_in_multi_request_paths=sum(n for n in Counter(r["final_cif"] for r in m if r["final_cif"]).values() if n>1)))
    write_json(OUT/"audit/mapping_summary.json",counts)
    with (OUT/"audit/mapping_inputs.sha256").open("w") as f:
        for p in sorted(files|{Path(r["final_cif"]) for r in maps if r["final_cif"]}):
            f.write(f"{sha(p)}  {p}\n")
    if any(e["phase"]=="endpoint_link" for e in errors):
        raise RuntimeError("unresolved endpoint identity; stop class analysis")
    print(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
