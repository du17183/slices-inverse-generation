"""Independent readback of published token and endpoint receipts."""
from collections import Counter
from pathlib import Path
from constraints import Grammar,State
from io33 import HERE,DATA,STOI,VOCAB,EOS,WINDOW,D,decode_completion,dump,read,digest,ROOT

def main():
    g=Grammar(STOI)
    receipt=read(DATA/"gpu_receipt.json")
    ident=receipt["ckpt"]
    assert digest(ROOT/ident["source"])==ident["sha256"]
    check=Counter()
    e=read(DATA/"endpoint.json")
    d={}
    for arm,info in e["results"].items():
        raw=read(HERE/"runs/endpoint"/arm/"outcomes.json")
        assert len(raw)==48 and {r["candidate_id"] for r in raw}==set(range(48))
        assert sum(r["reasonable"] for r in raw)==info["reasonable"]
        assert len(info["unique_ids"])==info["unique"]
        for r in raw:
            assert r["weight_sha"]==ident["sha256"]
            s,e,phase=decode_completion(r["token_ids"])
            assert (s or "",e,phase)==(r["slices"],r["first_eos"],r["readout_status"])
            if r["full_reconstruction"]:
                end=Path(r["evidence_dir"])/r["structure_json"]
                assert end.is_relative_to(HERE/"runs/endpoint") and end.is_file() and end.with_suffix(".cif").is_file()
                check["endpoints"]+=1
        d[arm]=dict(Counter(r["status"] for r in raw))
    directories=sorted((HERE/"runs/micro").glob("*"))
    for path in directories:
        for f in sorted(path.glob("row*.json")):
            obj=read(f)
            if path.name.startswith("S0_"):
                continue
            for seq in obj["results"]:
                state=State(g)
                for i,x in enumerate(seq):
                    assert VOCAB[x] in state.allowed(WINDOW-i,2)
                    state.append(VOCAB[x])
                    check["legal_positions"]+=1
                    if x==EOS:
                        assert all(a==x for a in seq[i:])
                        break
                check["requests"]=check["requests"]+1
    assert len(directories)==16 and check["requests"]==14*24
    release=(HERE/"logs/pilot_resource.log").read_text().rstrip().endswith("GPU release snapshot")
    assert release and receipt["held_s"]<=D["gpu_budget_seconds"]
    assert len(list((HERE/"reports").glob("P33_*")))==12
    dump(DATA/"integrity.json",dict(passed=True,report_files=12,source_sha=ident["sha256"],
          endpoint_statuses=d,independent_frozen_mask_replay=dict(check),held_s=receipt["held_s"],
          device_released=release))
    print("P33 integrity PASS",check)

if __name__=="__main__":
    main()
