"""Recover all frozen P30 requests and independently audit the readout identity."""
from collections import Counter
from pathlib import Path
import time

from io31 import A30,B30,DATA,ROOT,archive_member,condition_key,decode_completion,dump,read,rows


def add(table,path,archive,cohort,model,weight):
    sha=archive_member(archive,path)
    for old in read(path):
        body,first,status=decode_completion(old["token_ids"])
        assert (body or "",first,status)==(old["slices"],old["first_eos"],old["readout_status"])
        r={**old,"cohort":cohort,"condition_key":condition_key(old),
           "outcomes_source":str(path.relative_to(ROOT)),"model_path":model or
           f"experiments/baseline_{old['task']}_seed{old['train_seed']}/baseline.pt"}
        if weight is not None:
            assert r["weight_sha"]==weight
        if r["full_reconstruction"]:
            endpoint=Path(r["evidence_dir"])/r["structure_json"]
            assert endpoint.exists() and endpoint.with_suffix(".cif").exists()
        table.append(r)
    return {"path":str(path.relative_to(ROOT)),"sha":sha}


def main():
    start=time.monotonic()
    ledger=[]
    assets=[]
    for file in sorted(A30.glob("runs/*/outcomes.json")):
        assets.append(add(ledger,file,A30,"P30-A",None,None))
    for file in sorted(B30.glob("curriculum/runs/*/*/evaluation/outcomes.json")):
        model=file.parents[1]/"model.pt"
        receipt=read(file.parents[1]/"train_receipt.json")
        assets.append(add(ledger,file,B30,"P30-B",str(model.relative_to(ROOT)),receipt["weight_sha"]))
    assert len(ledger)==3600 and len({r["sample_id"] for r in ledger})==3600
    counts=Counter((r["cohort"],r["arm"],r["task"],r["train_seed"],r.get("model_arm","M0"),
                    r["target_system"]) for r in ledger)
    population=[dict(cohort=k[0],decoder=k[1],task=k[2],seed=k[3],model_arm=k[4],crystal_system=k[5],n=n)
                for k,n in sorted(counts.items())]
    dump(DATA/"p30_request_index.json",ledger)
    dump(DATA/"p30_pool_inventory.json",dict(requests=len(ledger),checksum=assets,
          group_counts=population,elapsed_s=time.monotonic()-start))
    print("P30 identity reconciled",len(ledger),len(population),flush=True)

if __name__=="__main__":
    main()
