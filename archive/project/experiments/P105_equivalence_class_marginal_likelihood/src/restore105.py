"""Bind exact token identities and full EOS scores to the six archived P104 models."""
from common105 import *

import csv
import math

def parse_tokens(tokens, vocab):
    assert tokens[0]==vocab[">"] and tokens[-1]==vocab["<"]
    assert not ({vocab[">"],vocab["<"]} & set(tokens[1:-1]))
    assert len(tokens)-1<=415
    inverse={i:s for s,i in vocab.items()}
    return " ".join(inverse[i] for i in tokens[1:-1])

def record(prefix,references):
    p=asset(*prefix)
    references.append(dict(stage=prefix[0],relative_path=str(prefix[1]),sha256=registry(prefix[0])[str(prefix[1])]))
    return p

def main():
    c=[]
    lock=load(record((104,"manifests/training_contract.json"),c))
    cases=load(record((104,"manifests/cases.json"),c))
    init=Path(lock["source"]["path"])
    assert sha(init)==lock["source"]["sha"]
    c.append(dict(stage="P104_INPUT",relative_path=str(init),sha256=lock["source"]["sha"]))
    assert len(lock["schedules"])==3
    vocab=load(record((100,"manifests/vocabulary.json"),c))
    assert len(vocab)==183
    hist=rows(record((103,"manifests/P103_equivalent_view_manifest.csv"),c))
    h=[r for r in hist if r["split"]=="train" and r["usable_alt"]=="True"]
    assert len(h)==6904 and len({r["structure_id"] for r in h})==1734
    assert all(r["level2"]==r["E3_for_training"]=="CERTIFIED" and r["node_map"] and r["edge_slot_map"] for r in h)
    e3=[r for r in rows(record((103,"reports/P103_geometry_readonly_recheck.csv"),c)) if r["comparison"]=="quarantined_direct_pair"]
    assert len(e3)==11 and len({r["group"] for r in e3})==3
    historical=rows(record((103,"reports/P103_sensitivity_aggregate.csv"),c))
    assert [int(r["groups"]) for r in historical if r["model"]=="Frozen P17-M1 eform"]==[238]
    adm0=rows(record((104,"manifests/P104_equivalence_admission.csv"),c))
    adm={r["structure_id"]:r for r in adm0 if r["split"]=="test" and r["admission_status"]=="ELIGIBLE_HELDOUT_ONLY"}
    assert len(adm)==238
    folds=rows(record((104,"manifests/P104_structure_identity_manifest.csv"),c))
    assert Counter(r["split"] for r in folds)==dict(train=20000,val=238,test=238)
    assert {r["structure_id"] for r in folds if r["split"]=="test"}==set(adm)
    prev=load(record((104,"data/view_split_identity.json"),c))
    assert prev["exact_view_cross_fold"]==0
    train_receipts=rows(record((104,"reports/P104_training_by_seed.csv"),c))
    generation=rows(record((104,"reports/P104_generation_all_requests.csv"),c))
    assert len(generation)==1800 and len({x["sample_id"] for x in generation})==1800
    d20000=record((81,"manifests/D20000_rows.json"),c)
    assert sha(d20000)==lock["dataset_asset_sha256"]
    d_entries=load(d20000)
    assert len(d_entries)==20000
    viewsets=load(record((104,"data/P104_training_views_token_ids.json"),c))
    assert len(viewsets)==1844 and sum(len(v)-1 for v in viewsets.values())==1869
    held={r["group"]:r for r in load(record((62,"equivalent_views/test.json"),c))}
    assert set(adm)==set(held)
    for group,a in adm.items():
        row=held[group]
        cert=json.loads(a["certificate"])
        mapping=json.loads(a["edge_mapping"])
        assert a["historical_family"]=="" and a["level2_result"]=="CERTIFIED" and a["c2"]=="PASS"
        assert cert["graph_sha256"]==cert["alternative_graph_sha256"]
        assert mapping and sorted(q[0] for q in mapping)==list(range(len(mapping)))
        assert all(s==1 for _,s in mapping)
        assert len(row["A0"])==len(row["A1"]) and Counter(row["A0"])==Counter(row["A1"])
        assert row["A0"]!=row["A1"]
        for k,field in (("A0","original"),("A1","alternative")):
            txt=parse_tokens(row[k],vocab)
            assert txt==a[field+"_slices"] and hash_text(txt)==a[field+"_sha256"]
    probabilities=[]
    for seed in SEEDS:
        for arm in ARMS:
            case=cases[f"{seed}_{arm}"]
            weight=Path(case["path"])
            expected=case["sha256"]
            assert case["step"]==625 and weight.is_file()
            assert sha(weight)==expected==registry(104)[str(weight.relative_to(stage(104)))]
            c.append(dict(stage=104,relative_path=str(weight.relative_to(stage(104))),sha256=expected))
            raw=load(record((104,f"checkpoints/{seed}/{arm}/test_multiview_nll.json"),c))
            assert raw["weight_sha256"]==expected and len(raw["rows"])==476
            assert len({(r["structure_id"],r["view"]) for r in raw["rows"]})==476
            for r in raw["rows"]:
                g,v=r["structure_id"],r["view"]
                graph=held[g]
                a=adm[g]
                seq=graph[v]
                nll=float(r["full_nll"])
                assert math.isfinite(nll) and type(r["tokens"]) is int and nll>=0
                assert r["tokens"]==len(seq)-1==int(a["token_length"])
                assert math.isclose(nll/r["tokens"],float(r["token_nll"]),rel_tol=0,abs_tol=1e-12)
                field="original" if v=="A0" else "alternative"
                probabilities.append(dict(seed=seed,arm=arm,structure_id=g,view=v,token_ids_sha256=hash_text(canonical(seq)),
                   text_sha256=a[field+"_sha256"],tokens=r["tokens"],complete_EOS=True,full_nll=nll,
                   log_probability=-nll,nll_per_token=r["token_nll"],formation_energy=graph["energy"],
                   crystal_system=graph["system"],graph_identity=json.loads(a["certificate"])["graph_sha256"],
                   level2="CERTIFIED",level3=a["level3_result"],checkpoint_sha256=expected))
    for r in train_receipts:
        assert (int(r["updates"]),int(r["train_tokens"]),int(r["structure_exposures"]))==(625,2876001,20000)
    emit(R/"P105_view_probability_manifest.csv",probabilities)
    emit(M/"P105_source_receipts.csv",c)
    tab=Counter(len(v) for v in viewsets.values())
    tab[1]=len(d_entries)-len(viewsets)
    save(D/"P105_input_audit.json",dict(
        historical_train_groups=1734,historical_train_alts=6904,historical_11_pairs=e3,
        restored_score_rows=len(probabilities),model_cases=len(cases),seed_ids=list(SEEDS),same_test_groups=238,
        training_view_counts_including_canonical=dict(sorted(tab.items())),
        training_tokens_per_arm_per_seed=2876001,D20000_total_rows=len(d_entries),formal_request_rows=len(generation),
        test_view_counts={2:238},K_candidates_available=[1,2],missing_models_at_K4_or_more=list(ARMS),
        train_test_exact_overlap=prev["exact_view_cross_fold"],horizon=415,checkpoint_hashes={k:v["sha256"] for k,v in cases.items()},
        P104_train_evidence=train_receipts,new_forward_calls=0))
    print("P105 archive integrity PASS",len(probabilities),len(c),flush=True)

if __name__=="__main__":
    main()
