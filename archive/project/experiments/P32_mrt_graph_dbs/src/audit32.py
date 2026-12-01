"""Verify all delivered request identities, endpoints, and stopping boundaries."""
from collections import Counter
from pathlib import Path

from io32 import DATA,HERE,M,decode_completion,digest,dump,read,rows

def main():
    manifests={}
    scopes=[(HERE/"runs/pool",2048)]+[(HERE/"runs/pilot"/a,200) for a in ("M0","M1","M2","M3")]
    for path,n in scopes:
        records=read(path/"outcomes.json")
        identity={r["sample_id"] for r in records}
        originals={r["sample_id"]:r for f in sorted(path.glob("*/raw.json")) for r in read(f)}
        assert len(records)==len(identity)==len(originals)==n and identity==originals.keys()
        states=Counter()
        for r in records:
            actual=originals[r["sample_id"]]
            assert r["token_ids"]==actual["token_ids"] and r["weight_sha"]==actual["weight_sha"]
            text,eos,status=decode_completion(r["token_ids"])
            assert (text or "",eos,status)==(r["slices"],r["first_eos"],r["readout_status"])
            states[r["status"]]+=1
            if r["full_reconstruction"]:
                endpoint=Path(r["evidence_dir"])/r["structure_json"]
                assert endpoint.is_file() and endpoint.with_suffix(".cif").is_file()
                assert endpoint.is_relative_to(path)
        if path.name in ("M1","M2","M3"):
            rec=read(path/"train_receipt.json")
            assert digest(path/"model.pt")==rec["weight_sha"] and rec["updates"]==M["updates"]
            assert rec["rows"]==2980 and rec["num_targets"]==531190
        manifests[str(path.relative_to(HERE))]=dict(requests=n,status=dict(states),full_endpoints=sum(r["full_reconstruction"] for r in records))
    labels=rows(DATA/"mrt_candidate_manifest.csv")
    grp=[set(r["crystal_group"] for r in labels if r["split"]==s and r["risk"] in ("0","1")) for s in ("train","validation")]
    assert len(labels)==2048 and not (grp[0]&grp[1])
    prefix=read(DATA/"prefix_graph_snapshots.json")
    assert len(prefix)==1075 and len({r["sample_id"] for r in prefix})==1075
    done=read(DATA/"p32_decision.json")
    assert done["MRT"]==done["graph_dbs"]=="STOP" and done["allow_seed_expansion"] is False
    for k in ("pool","pilot"):
        log=(HERE/f"logs/{k}_resource.log").read_text()
        assert log.rstrip().endswith("GPU release snapshot")
    assert len(list((HERE/"reports").glob("P32_*")))==15
    dump(DATA/"integrity.json",dict(request_scopes=manifests,risk_labels=len(labels),prefix_snapshots=len(prefix),
         train_validation_crystal_groups_disjoint=True,pilot_complete=True,gpu_resources_released=True,report_files=15))
    print("P32 request identity and complete archive verification PASS")

if __name__=="__main__":
    main()
