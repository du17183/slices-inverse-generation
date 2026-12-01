"""Join fixed historical pools and recover model log probabilities on CPU."""
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from io28 import *
from model27 import model,read_weight
from io27 import SYSTEMS
from readout28 import decode_completion

SOURCE=P17/"runs/eform/42/M0/generation"
CHECKPOINT=EXP/"baseline_eform_seed42/baseline.pt"


def catalog():
    pin=digest(CHECKPOINT)
    timing=read(SOURCE/"timing.json")
    assert timing["weight_sha"]==pin
    pool=[]
    counts={}
    for dec in MODES:
        q=[]
        used=[]
        for bi in range(5):
            p=SOURCE/f"{dec}_{bi}.jsonl"
            hist=p.with_suffix("")/"evaluation/outcomes.json"
            rows_=jsonl(p)
            results=read(hist)
            assert len(rows_)==len(results)==20
            claimed={q["sample_id"]:q for q in results}
            for r in rows_:
                if r["candidate_id"]>=PLAN["mbr_pool_k"]:
                    continue
                assert bi<4
                b=claimed[r["sample_id"]]
                assert r["token_ids"]==b["token_ids"] and r["weight_sha"]==pin
                assert r["condition"]=={"formation_energy_per_atom":CENTER}
                body,eos,status=decode_completion(r["token_ids"])
                same=body is not None and body==r["slices"]
                geom=bool(b["reasonable"] and same)
                assert not (b["reasonable"] and body is not None and not same),f"New readout conflict {r['sample_id']}"
                f=p.with_suffix("")/"evaluation"/b["structure_json"] if b.get("structure_json") else None
                cif=f.with_suffix(".cif") if f else None
                o=b.get("eform_proxy")
                eligible=geom and o is not None and math.isfinite(o)
                recon="NO_EOS"+":" if body is None else ""
                q.append(dict(**r,batch_source=str(p.relative_to(ROOT)),sample_file_sha256=digest(p),
                    prior_outcome_sha256=digest(hist),first_eos_body=body,token_gate=status,
                    historical_status=b["status"],geometry_status="PASS" if geom else recon+b["status"],valid=geom,
                    endpoint_json=str(f.relative_to(ROOT)) if f else None,
                    endpoint_json_sha=digest(f) if f else None,cif=str(cif.relative_to(ROOT)) if cif else None,
                    cif_sha=digest(cif) if cif else None,
                    proxy_formation=o if eligible else None,reasonable_original=b["reasonable"],
                    lattice_condition=b.get("lattice_condition"),relax_converged=b.get("relax_converged"),
                    reconstruction_service_s=b["wall_s"],native_periodic_graph=bool(b["native_graph_ok"])))
                if bi not in used:
                    used.append(bi)
        q.sort(key=lambda x:x["candidate_id"])
        assert [v["candidate_id"] for v in q]==list(range(PLAN["mbr_pool_k"]))
        counts[dec]=dict(raw=len(q),geometry_pass=sum(x["valid"] for x in q),
              graph_pass=sum(x["native_periodic_graph"] for x in q),
              historical_gpu_seconds_batches_touching_K=sum(timing["seconds"][f"{dec}_{idx}"] for idx in used),
              historical_gpu_exposure_rows=len(used)*20,
              historical_CIF=len([v for v in q if v["cif"] is not None]),
              historical_cpu_request_service_seconds=sum(x["reconstruction_service_s"] or 0. for x in q))
        pool.extend(q)
    assert len({x["sample_id"] for x in pool})==2*PLAN["mbr_pool_k"]
    return pool,counts


@torch.inference_mode()
def rescore(pool):
    net=model().eval()
    net.load_state_dict(read_weight(CHECKPOINT),strict=True)
    seqs=[r["token_ids"][:r["first_eos"]+1] if r["first_eos"] is not None else r["token_ids"] for r in pool]
    groups=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    for start in range(0,len(groups),16):
        ixs=groups[start:start+16]
        n=max(len(seqs[i]) for i in ixs)
        tok=torch.tensor([seqs[i]+[EOS]*(n-len(seqs[i])) for i in ixs],dtype=torch.long)
        b=len(ixs)
        x=torch.cat((torch.full((b,1),BOS,dtype=torch.long),tok[:,:-1]),dim=1)
        p=torch.full((b,1),CENTER,dtype=torch.float32)
        s=F.one_hot(torch.tensor([SYSTEMS.index(pool[i]["target_system"]) for i in ixs]),7).float()
        z=net(x,prop=p,sym=s)[0].log_softmax(-1)
        vv=z.gather(-1,tok[...,None]).squeeze(-1)
        assert bool(torch.isfinite(vv).all())
        for j,i in enumerate(ixs):
            a=len(seqs[i])
            logp=float(vv[j,:a].sum())
            pool[i].update(model_log_probability=logp,log_prob_per_token=logp/a,score_tokens=a)
        print("Pool teacher forcing",start+b,len(pool),flush=True)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(12)
    begun=time.monotonic()
    p,c=catalog()
    # Copy provenance and raw candidate records once, before any selection.
    dump(HERE/"data/locked_candidate_pool_pre_scores.json",p)
    rescore(p)
    dump(HERE/"data/locked_candidate_pool.json",p)
    dump(HERE/"data/candidate_pool_summary.json",dict(groups=c,cpu_wall_s=time.monotonic()-begun,
             generator_sha256=digest(CHECKPOINT),fixed_pool_sha=digest(HERE/"data/locked_candidate_pool.json"),
             source=str(SOURCE.relative_to(ROOT)),probability="raw LM conditional teacher forced through first EOS else entire horizon",
             candidates_generated_in_P28=0,selection_k=PLAN["mbr_pool_k"]))
    print("candidate pool ready",c,flush=True)


if __name__=="__main__":
    main()
