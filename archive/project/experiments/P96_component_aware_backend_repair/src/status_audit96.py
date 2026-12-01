"""Re-exercise inferred GFN-FF conflicts without treating them as graph rejections."""
from collections import Counter
from pathlib import Path
import gzip
import json

from evidence96 import D,HIST,HERE,M,P,R,read,rows,emit,dump,digest,ident
from guarded_cpu96 import GeometryDeadline
from replay95 import copies


def main():
    copies()
    original={r["id"]:r for r in read(HIST/"manifests/history_rows.json")}
    with gzip.open(P[73]/"manifests/C0_C2_original_outcomes.jsonl.gz","rt") as stream:
        legacy={r["sample_id"]:r for r in map(json.loads,stream) if r["arm"]=="C2"}
    panel=rows(D/"P96_historical_8100_results.csv")
    old=rows(R/"P96_p73_failure_regression.csv")
    groups=[(panel,"id","status","current_receipt"),(old,"sample_id","new_status","p96_receipt")]
    changes=[]
    with GeometryDeadline(D/"post_status_guards"/"worker") as worker:
        for records,key,status,claim in groups:
            for r in records:
                if r[status]!="INVALID_STRUCTURE" or not r.get(claim):
                    continue
                x=read(r[claim])
                if not x.get("native_pass"):
                    continue
                assert x["diagnostics"].get("gfnff_policy")=="certified_signed_slot_alias"
                id=r[key]
                if id in original:
                    h=original[id]
                    raw,seed,index,cert=h["raw"],h["reconstruction_rng_seed"],h["index"],h["parser_hash"]
                else:
                    h=legacy[id]
                    raw,seed,index,cert=h["slices"],h["rng_seed"]+h["candidate_id"],h["candidate_id"],None
                path=D/"post_status_guards"/ident(id)[:20]
                out=worker.call(raw,seed,index,path,certificate=cert)
                assert out["status"]=="NUMERIC_FAILURE" and out["native_pass"]
                assert out["input_sha256"]==x["input_sha256"] and not out["geometry_endpoint"]
                assert out["diagnostics"]["gfnff_conflicts"]==x["diagnostics"]["gfnff_conflicts"]
                changes.append(dict(sample_id=id,prior_status=r[status],new_status=out["status"],
                     previous_receipt=r[claim],previous_receipt_sha256=digest(r[claim]),
                     revised_receipt=str(path/"guarded_result.json"),revised_sha256=digest(path/"guarded_result.json")))
                r[status]=out["status"]
                r[claim]=str(path/"guarded_result.json")
                if "reason" in r:
                    r["reason"]=out["reason"]
    assert len(changes)==6
    emit(R/"P96_force_field_status_audit.csv",changes)
    raw_panel=D/"P96_historical_8100_results.csv"
    (D/"historical_status_pre_forcefield_audit.csv").write_bytes(raw_panel.read_bytes())
    raw_older=R/"P96_p73_failure_regression.csv"
    (D/"p73_status_pre_forcefield_audit.csv").write_bytes(raw_older.read_bytes())
    emit(raw_panel,panel)
    emit(raw_older,old)
    for filename,key,value in (("model_panel_summary.json","statuses",Counter(r["status"] for r in panel)),
                                ("older_history_summary.json","transition",Counter(r["new_status"] for r in old))):
        p=M/filename
        s=read(p)
        s[key]=value
        s["forcefield_status_receipt"]=str(R/"P96_force_field_status_audit.csv")
        dump(p,s)
    print("Verified new classification for six native-valid force-field conflicts",flush=True)


if __name__=="__main__":
    main()
