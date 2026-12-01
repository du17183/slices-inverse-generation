"""Check provenance, exposures, endpoint pairing and final device state."""
import subprocess

from study47 import DATA, EOS, HERE, PLAN, ROOT, data, dump, root, sha, weight_path


def main():
    for manifest in ("prereg","execution"):
        subprocess.run(["sha256sum","--quiet","-c",f"config/{manifest}.sha256"],cwd=HERE,check=True)
    for file,h in data(DATA/"source_lock.json").items():
        assert sha(ROOT/file)==h,file
    g=data(DATA/"gpu_receipt.json")
    assert g["status"]=="PASS" and g["elapsed_s"]<=PLAN["gpu_cap_s"]
    assert data(DATA/"cpu_receipt.json")["status"]=="PASS"
    needed=PLAN["gen_count"]
    roster=data(DATA/"roster.json")
    assert len(roster)==needed
    counts=dict(main_requests=0,matched_cost_requests=0,checkpoints=0,geometry_files=0,watchdogs=0)
    for a in PLAN["trained"]:
        r=data(root(a)/"receipt.json")
        assert r["update_count"]==2000 and r["counts"]["input_tokens"]==9266069
        assert r["counts"]["next_labels"]==9266069 and r["counts"]["future_labels"]==9202069
        assert r["params"]==54522880
        for fold in root(a).glob("step_*"):
            idfile=fold/"identities.json"
            if idfile.exists():
                id=data(idfile)
                assert sha(fold/"model.pt")==id["model_sha"] and sha(fold/"optimizer.pt")==id["optimizer_sha"]
                counts["checkpoints"]+=1
    for a in (*PLAN["arms"],"A6T"):
        for d in ("C0","C2"):
            loc=root(a)/d
            x=data(loc/"outcomes.json")
            t=data(loc/"decode_timing.json")
            ids=weight_path(a)
            assert t["weight_sha"]==ids[1] and t["model_step"]==ids[2] and not t["future_heads_called"]
            assert len(x)==needed
            counts["main_requests" if a!="A6T" else "matched_cost_requests"]+=len(x)
            for row,rec in zip(x,roster,strict=True):
                z=row["token_ids"]
                assert (row["request_id"],row["rng_seed"],row["condition"],row["target_system"])==(
                        rec["request_id"],rec["rng"],rec["condition"],rec["target_system"])
                assert len(z)==415 and row["first_eos"]==(z.index(EOS) if EOS in z else None)
                if row.get("structure_json"):
                    file=loc/"reconstruction"/row["structure_json"]
                    assert file.is_file() and file.with_suffix(".cif").is_file()
                    counts["geometry_files"]+=1
            if (loc/"cpu_watchdog_events.json").is_file():
                counts["watchdogs"]+=len(data(loc/"cpu_watchdog_events.json"))
    assert (counts["main_requests"],counts["matched_cost_requests"])==(7000,1000)
    assert len(list((HERE/"reports").glob("P47_*")))==15
    dump(DATA/"verification.json",dict(status="PASS",gpu=g["card"],remaining=g["remaining_target_pids"],**counts))
    print(counts,flush=True)


if __name__=="__main__":
    main()
