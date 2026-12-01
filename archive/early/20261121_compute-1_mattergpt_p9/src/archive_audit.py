"""Inventory existing reconstruction records and certify a historical model on CPU."""
import configparser
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


import torch

from data_audit import BASE, OUT
from predictors import csv_output

FOLD_DIR=BASE/"p15_20261120/configs"
NATIVE=BASE/"upstream/MatterGPT/1_train_generate"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_sha(f)


def stream_sha(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(2**20),b""):
        h.update(block)
    return h.hexdigest()


def load_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_weights():
    sys.path.insert(0,str(NATIVE))
    from model import MatterGPT, MatterGPTConfig
    from torch import nn

    vocab=json.loads((FOLD_DIR/"split_manifest_v2.json").read_text())["vocab"]
    output=[]
    specs=[
        ("P15_seed42",BASE/"p15_20261120/results/p15/clean_baseline_gpu/clean.pt"),
        *((f"P16_seed{s}",BASE/f"p16_20261120/results/p16/C_train/seed_{s}/clean.pt") for s in (43,44,45)),
        ("P0_formal",BASE/"results/baseline/formal_train/model/eform_bandgap.pt"),
        ("P0_smoke",BASE/"results/baseline/smoke_train/model/eform_bandgap.pt"),
    ]
    for name, p in specs:
        config=configparser.ConfigParser()
        ini=p.with_suffix(".ini")
        assert config.read(ini), ini
        conf={k:int(v) for k,v in config["ModelParameters"].items()}
        vp=p.with_name("clean_vocab.json" if p.stem=="clean" else "eform_bandgap_vocab.json")
        raw=json.loads(vp.read_text())
        if isinstance(raw,dict) and "stoi" in raw:
            raw=raw["stoi"]
        tokens=sorted(raw,key=raw.get) if isinstance(raw,dict) else raw
        actual=sha(p)
        receipt=p.with_name("checkpoint.sha256")
        expected=receipt.read_text().split()[0] if receipt.is_file() else None
        assert expected is None or expected==actual,name
        d={"id":name,"checkpoint":str(p),"bytes":p.stat().st_size,"sha256":actual,
           "previous_sha":expected,"config_file":str(ini),"config_sha256":sha(ini),"config":conf,
           "vocab_file":str(vp),"vocab_sha256":sha(vp),"matches_split_full_vocab":tokens==vocab,
           "training_protocol": "fixed disjoint P15 folds" if name.startswith(("P15","P16")) else "legacy published train/validation files",
           "validated_forward_in_P9":False}
        assert tokens==vocab and conf["block_size"]==415 and conf["num_props"]==2,name
        # Model allocation on meta, safe tensor-only deserialization with CPU mmap.
        with torch.device("meta"):
            model=MatterGPT(MatterGPTConfig(**conf))
        sd=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
        incompatible=model.load_state_dict(sd,strict=True,assign=True)
        assert not incompatible.missing_keys and not incompatible.unexpected_keys
        d["strict_cpu_tensor_load"]="PASS"
        d["state_keys"]=len(sd)
        d["n_parameters"]=sum(x.numel() for x in model.parameters())
        d["position_keys"]={k:list(v.shape) for k,v in sd.items() if "pos" in k.lower()}
        d["dtype_set"]=sorted({str(v.dtype) for v in sd.values()})
        output.append(d)
        del sd,model
    assert not torch.cuda.is_initialized()
    (OUT/"audit/local_checkpoints.json").write_text(json.dumps(output,indent=2)+"\n")


def reconstruction():
    baseline=BASE/"results/baseline"
    source=baseline/"decode_results.csv"
    gen={x["candidate_id"]:x for x in map(json.loads,(baseline/"generated_candidates.jsonl").read_text().splitlines())}
    prox={x["candidate_id"]:x for x in map(json.loads,(baseline/"bandgap_proxy/predictions.jsonl").read_text().splitlines()) if x["scope"]=="generated_endpoint"}
    novelty={x["candidate_id"]:x for x in load_rows(baseline/"structure_quality/structure_novelty.csv")}
    records=load_rows(source)
    assert len(records)==len(gen)==len(prox)==len(novelty)==1000
    vals=[]
    for x in records:
        i=x["candidate_id"]
        assert x["SLICES"]==gen[i]["SLICES"]
        assert float(x["target_eform"])==gen[i]["target_eform"]
        assert float(x["target_bandgap"])==gen[i]["target_bandgap"]
        assert novelty[i]["decode_status"]==x["decode_status"]
        full=x["decode_status"]=="FULL_STRUCTURE_RETURNED"
        struct=json.loads(x["structures"]) if full else []
        final=Path(struct[-1]) if full else None
        vals.append({"cohort":"historical_legacy_1000","candidate_id":i,"arm":"legacy_MatterGPT","train_seed":"",
                     "sampling_seed":x["seed"],"target_eform":x["target_eform"],"target_gap":x["target_bandgap"],
                     "reconstruction_status":x["decode_status"],"converged":x["relax_converged"],"full_endpoint":full,
                     "stage3":str(final) if full else "","final_exists":final.is_file() if full else "",
                     "decode_seconds":x["wall_seconds"],"generation_seconds_per_request":x["wall_seconds_per_requested"],
                     "mlip_eform":x["eform_ml_per_atom"],"alignn_gap":prox[i].get("prediction_eV"),
                     "novelty_reference":novelty[i]["comparison_reference_size"],"structure_unseen":novelty[i]["strictly_unseen_in_bundled"],
                     "unique_id":novelty[i]["generated_cluster_rep"],"dft_complete":False,"source":str(source)})
    for p,partition,n in (("p16","C_eval",1200),("p17","A_eval",3000)):
        path=BASE/f"{p}_20261120/results/{p}/{partition}/request_outcomes.csv"
        rows=load_rows(path)
        assert len(rows)==len({r["candidate_id"] for r in rows})==n
        for x in rows:
            full=x["full_structure"]=="True"
            sp=x["structure_path"]
            vals.append({"cohort":f"{p}_{partition}","candidate_id":x["candidate_id"],"arm":x["arm"],
                         "train_seed":x["train_seed"],"sampling_seed":x["sampling_seed"],"target_eform":x["target_eform"],
                         "target_gap":x["target_bandgap"],"reconstruction_status":x["decode_status"],"converged":"",
                         "full_endpoint":full,"stage3":sp,"final_exists":Path(sp).is_file() if full and sp else "",
                         "decode_seconds":x["decoder_seconds"],"generation_seconds_per_request":x["amortized_seconds"],
                         "structure_unseen":x["novel_to_train"],"unique_id":x["unique_structure"],
                         "novelty_reference":"training reference","dft_complete":False,"source":str(path)})
    csv_output("reconstruction/available_reconstruction_records.csv",vals)
    summary=[]
    for cohort in dict.fromkeys(r["cohort"] for r in vals):
        block=[r for r in vals if r["cohort"]==cohort]
        for arm in ("all",*dict.fromkeys(r["arm"] for r in block)):
            rr=block if arm=="all" else [r for r in block if r["arm"]==arm]
            summary.append({"cohort":cohort,"arm":arm,"n_requested":len(rr),"full":sum(r["full_endpoint"] for r in rr),
                            "full_file_present":sum(r["final_exists"] is True for r in rr),
                            "confirmed_converged":sum(r["converged"]=="True" for r in rr),
                            "joint_independent_dft_labels":sum(r["dft_complete"] for r in rr),
                            "historical_formation_proxy_rows":sum(bool(r.get("mlip_eform")) for r in rr),
                            "historical_gap_proxy_rows":sum(r.get("alignn_gap") is not None for r in rr),
                            "statuses":dict(Counter(r["reconstruction_status"] for r in rr))})
    csv_output("reconstruction/coverage_summary.csv",summary)
    print(*summary,sep="\n",flush=True)


if __name__=="__main__":
    reconstruction()
    check_weights()
