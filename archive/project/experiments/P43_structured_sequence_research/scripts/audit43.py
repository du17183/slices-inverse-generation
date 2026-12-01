"""Verify archive provenance, split integrity, and downstream go criteria."""
from common43 import HERE,M,ROOT,PROC,csvrows,data,sha,splitpath,stream,write
from event43 import BOS,EOS,serialized
from corrupt43 import trace_path


def main():
    sources=data(M/"source_manifest.json")
    assert len(sources)==len(csvrows(M/"source_manifest.csv"))
    for name,expected in sources.items():
        assert sha(ROOT/name)==expected,name
    result=data(M/"events_summary.json")
    sizes={k:v["groups"] for k,v in result["coverage"].items()}
    assert result["a_exact_count"]==2141
    assert sum(sizes[k] for k in sizes if k.startswith("B_"))==24668
    assert not result["roundtrip_errors"]
    expected=set(sizes)
    rows=csvrows(M/"event_manifest.csv")
    assert len(rows)==sum(sizes.values())
    events={}
    for split in expected:
        events[split]={}
        for r in stream(splitpath(split)):
            assert r["group"] not in events[split]
            assert r["ids"]==serialized(r["events"])
            assert r["ids"][0]==BOS and r["ids"][-1]==EOS
            events[split][r["group"]]=tuple(r["ids"])
        assert len(events[split])==sizes[split]
    assert events["A_train"]==events["B_overlap_A_train"]
    for k in ("A_train","A_val","A_protected56","B_external_train","B_external_validation"):
        for j in ("A_train","A_val","A_protected56","B_external_train","B_external_validation"):
            if j!=k:assert set(events[k]).isdisjoint(events[j]),(k,j)
    train=data(M/"probe_train_ids.json")
    assert len(train)==len(set(train))==8192
    assert set(train)<=set(events["B_external_train"])
    n_masks=0
    for s in ("A_val","B_external_train","B_external_validation","B_overlap_A_train"):
        n=0
        for rec in stream(trace_path(s)):
            original=events[s][rec["group"]]
            assert len(rec["arms"])==5
            assert len({len(m["positions"]) for m in rec["arms"]})==1
            for m in rec["arms"]:
                assert tuple(original[i] for i in m["positions"])==tuple(m["targets"])
                assert 0 not in m["positions"] and len(original)-1 not in m["positions"]
                if m["method"] in ("D3","D4","D5"):
                    assert m["partial_edges"]==0
                n_masks+=1
            n+=1
        assert n==sizes[s]
    hold=data(M/"denoise_probe.json")["data"]["B_external_validation"]["relative_to_D2"]
    passed=[m for m,q in hold.items() if q["nll"]["value"]<=-.02 and q["nll"]["ci"][1]<0
            and q["edge_exact"]["value"]>=.02 and q["edge_exact"]["ci"][0]>0]
    assert passed==["D3","D5"]
    typ=data(M/"event_probe.json")["result"]["B_external_validation"]["results"]["delta_nll"]
    assert typ["value"]>0
    assert len(csvrows(M/"candidate_ranking.csv"))==20
    assert len(list((HERE/"reports").iterdir()))==13
    assert data(M/"checkpoint_and_packing.json")["packing_rows"]==5705
    write(M/"verification.json",{"sources":len(sources),"event_rows":len(rows),"distinct_groups":
          len(set().union(*(set(p) for p in events.values()))),"corruption_arms":n_masks,
          "train_probe_groups":len(train),"report_count":13,"go_b_arms":passed,
          "new_training":False,"new_model_forward":0,"decision":"GO-B","status":"PASS"})


if __name__=="__main__":
    main()
