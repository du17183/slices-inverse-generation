"""Read-only verification of locks, endpoints, predictions, and paired candidates."""
from collections import Counter,defaultdict
from io111 import *
import numpy as np

def verify_manifest(f,anchor=H):
    for line in f.read_text().splitlines():
        expected, name=line.split("  ",1)
        assert sha(anchor/name)==expected,name

def count(stage,count_expected,checkpoint):
    s=D/stage
    root=s/"evaluation/work"
    rec=read(s/"generation_receipt.json")
    rows_=read(s/"generated.json")
    ids={r["record_id"]:r for r in rows_}
    e=read(root/"endpoint_records.json")
    assert len(ids)==len(rows_)==len(e)==count_expected
    assert {r["row_id"] for r in e}==set(ids)
    for t in rec["timings"]:
        assert sha(H/t["raw_path"])==t["sha256"]
    rec_sha=rec.get("generated_sha256")
    if rec_sha is not None:assert rec_sha==sha(s/"generated.json")
    h=read(s/"metric_receipt.json")
    fp=s/"fingerprints.npz"
    assert h["fp_sha"]==sha(fp) and h["requests"]==count_expected
    assert rec["model_sha"]==checkpoint
    ans=Counter()
    hashes={}
    for r in e:
        assert (r["token_ids"],r["slices"])==(ids[r["row_id"]]["token_ids"],ids[r["row_id"]]["slices"])
        gp=r["geometry"]
        if gp["cif"] is not None:
            f=Path(gp["cif"])
            if f not in hashes:hashes[f]=sha(f)
            assert gp["cif_sha256"]==hashes[f]
            ans["cif_rows"]+=1
            if gp["valid"]:
                f=Path(gp["structure_json"])
                if f not in hashes:hashes[f]=sha(f)
                assert hashes[f]==gp["structure_sha256"]
                ans["valid_geometry"]+=1
    if stage=="test":
        by=defaultdict(list)
        for r in rows_:
            if r["policy"]=="default":by[r["target_id"],r["sampling_seed"]].append(r)
        assert len(by)==(count_expected//25)*3
        assert {s for _,s in by}=={11101,11102,11103}
        assert all(len({r["request_id"] for r in rs})==8 and {r["draw_index"] for r in rs}==set(range(8)) for rs in by.values())
    for mode in ("p0","alignn"):
        q=root/mode
        p=read(q/"receipt.json")
        line=[x for x in (q/"predictions.jsonl").read_text().splitlines()]
        assert p["n"]==len(line) and sha(q/"predictions.jsonl")==p["predictions_sha"]
        assert len(set(json.loads(x)["structure_sha256"] for x in line))==len(line)
    pools=read(s/"pools.json")
    lookup={r["id"]:r for g in pools for r in g["rows"]}
    assert len(lookup)==len(ids) and set(lookup)==set(ids)
    with np.load(fp,allow_pickle=False) as tape:
        hs=set(tape["structure_sha"])
        assert len(hs)==len(tape["structure_sha"])
        assert all(np.isfinite(tape[t]).all() for t in ("rdf","element","volume","angles"))
        assert all(r["geom_sha"] in hs for r in lookup.values() if r["fingerprint"])
    sg=read(s/"selections.json")
    for o in sg:
        z=[lookup[r] for r in o["selected_ids"]]
        assert len(z)==(1 if o["method"]=="D0" else 2 if stage=="pilot" else 3)
        assert len(z)==len(set(o["selected_ids"]))
        assert all(x["target_id"]==o["target"] and x["seed"]==o["seed"] and x["draw"]<o["K"] for x in z)
    return dict(requests=len(ids),actual_pool_count=len(pools),input_endpoint_links=len(e),selection_rows=len(sg),verified_paths=len(hashes),**ans)

def main():
    for label in ("prereg","run_lock","selector_sources","validation_lock","provenance_addendum","C0_protocol","archive_sources"):
        verify_manifest(M/(label+".sha256"))
    lock=read(M/"identity.json")
    assert protocol()==lock["protocol"]
    cfg=lock["config"]
    checkpoint=cfg["service"]["checkpoint_sha256"]
    assert sha(lock["model"])==checkpoint
    for f,label in [("vocabulary","vocabulary_sha256"),("c2","c2_source_sha256")]:
        assert sha((W/cfg["files"][f]).resolve())==cfg["service"][label]
    p=read(M/"validation_lock.json")
    assert p["formal_go"]
    assert p["selection_source_sha256"]==sha(H/"src/select111.py")
    assert p["validation_pool_sha256"]==sha(D/"validation/pools.json")
    archive=[]
    for st,r in lock["rosters"].items():
        f=M/f"{st}_targets.json"
        assert r["sha256"]==sha(f)
        rr=read(f);assert r["count"]==len(rr);archive+=rr
    for k in ("target_id","material_id","cif_sha256","composition","reconstruction_seed"):
        assert len(set(r[k] for r in archive))==len(archive)
    summary={}
    for s,n in (("pilot",512),("validation",576),("test",25*p["test_n"])):
        summary[s]=count(s,n,checkpoint)
    c0=read(M/"C0_result.json") if (M/"C0_result.json").exists() else {}
    gst=sum(read(f)["seconds"] for f in M.glob("*_lease.json"))
    assert gst<=lock["total_cap_gpu_s"]
    if c0.get("status")=="PASS":
        t=read(M/"C0_gate.json")
        assert t["roster_sha"]==sha(M/"C0_locked_roster.json") and t["protocol_sha"]==sha(M/"C0_protocol.md")
        assert t["runner_sha256"]==sha(H/"src/confirm_c0.py")
        root=D/"C0_confirmation"
        rec=read(root/"generation_receipt.json")
        assert rec["checkpoint_sha256"]==checkpoint and rec["generated_sha256"]==sha(root/"generated.json")
        for r in rec["hashes"]:
            assert (sha(root/r["file"]),sha(root/r["sidecar"]))==(r["sha256"],r["sidecar_sha256"])
        raw=read(root/"generated.json")
        assert len(raw)==6*c0["n"] and len({r["row_id"] for r in raw})==len(raw)
        assert len({r["structure_id"] for r in raw})==c0["n"]
        summary["C0"]=dict(requests=len(raw),paired_crystals=c0["n"],verified_logit_chunks=len(rec["hashes"]))
    out=dict(status="PASS",checkpoint_sha256=checkpoint,gpu_h=gst/3600,stages=summary,decision=read(M/"decision.json")["decision"],
             precommitted_files_reverified=True,historical_sources_modified=False)
    save(M/"delivery_verification.json",out)
    print(out)
if __name__=="__main__":main()
