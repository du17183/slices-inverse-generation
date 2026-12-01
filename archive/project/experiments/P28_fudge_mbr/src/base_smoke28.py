"""Establish if the label-free P27 checkpoint can generate legal structures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import time

import torch

from io28 import *
from model27 import model,read_weight,unset_condition
from generate27 import P16
from kv import KVDecoder
from constraints import Grammar
from structure_eval import init,calculate,mkdir_output
from readout28 import decode_completion

OUT=HERE/"data"/"fudge_unconditional_base"
OLD=P27/"runs/42"


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert read(HERE/"data/proxy_audit.json")["pass_gate"]
    start=time.monotonic()
    torch.set_num_threads(4)
    net=model()
    records=[]
    for key,path in [
        ("P14",EXP/"baseline_eform_seed42/baseline.pt"),
        ("P17 M1",P17/"runs/eform/42/M1/model.pt"),
        *[(k,OLD/k/"model.pt") for k in ARMS],("P27 pretrain",OLD/"pretrain/model.pt")
    ]:
        net.load_state_dict(read_weight(path),strict=True)
        records.append(dict(model=key,path=str(path.relative_to(ROOT)),sha256=digest(path),load="STRICT_OK",
                            seen_supervised_energy=key!="P27 pretrain"))
    OUT.mkdir()
    csv_out(OUT/"checkpoint_audit.csv",records)
    net.eval()
    g=Grammar(STOI)
    P16.p15.DEVICE="cpu"
    # Conditions supplied to the unchanged sampling adapter are removed by the
    # same stage-1 bias-only interface that was used during P27 pretraining.
    cases=[dict(candidate_id=i,condition={"formation_energy_per_atom":CENTER},target_system="cubic") for i in range(8)]
    jobs=[]
    times={}
    with torch.inference_mode(),unset_condition(net):
        p=torch.zeros((1,1))
        s=torch.zeros((1,7))
        prefix=torch.Generator().manual_seed(28109)
        x=torch.cat((torch.tensor([[BOS]]),torch.randint(len(STOI),(1,18),generator=prefix)),dim=1)
        reference=net(x,prop=p,sym=s)[0]
        cache=KVDecoder(net)
        logits=torch.cat([cache(x[:,:i+1],p,s)[0] for i in range(x.shape[1])],dim=1)
        diff=float((reference-logits).abs().max())
        assert diff<=1e-4
        for dec in MODES:
            folder=OUT/dec
            mkdir_output(folder)
            tt=time.monotonic()
            words,receipt=P16.decode(KVDecoder(net),g,cases,PLAN["seed"]+665,dec)
            times[dec]=time.monotonic()-tt
            data=[]
            for case,ids,rec in zip(cases,words,receipt,strict=True):
                r=P16.p15.readout(case,g.itos,ids,dec,rec,PLAN["seed"]+665)
                decoded,ep,st=decode_completion(ids)
                r.update(slices=decoded or "",decode_this=True,sample_id=f"BASE:{dec}:{r['candidate_id']}",readout_status=st,
                      formation_condition_applied=False,crystal_system_condition_applied=False,
                      evidence_dir=str(folder))
                data.append(r)
                jobs.append((str(folder),r))
            dump(folder/"raw_samples.json",data)
            print("CPU base smoke",dec,times[dec],flush=True)
    # Fork before calling CPU Torch in each evaluator; spawn avoids thread-pool inheritance.
    import multiprocessing as mp
    scratch=HERE/"runtime/base_smoke"
    scratch.mkdir()
    with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(scratch,),mp_context=mp.get_context("spawn")) as pool:
        result=list(pool.map(calculate,jobs))
    dump(OUT/"outcomes.json",result)
    by={d:dict(n=8,with_eos=sum(r["first_eos"] is not None for r in result if r["arm"]==d),
             graph_ok=sum(r["native_graph_ok"] for r in result if r["arm"]==d),
             reasonable=sum(r["reasonable"] for r in result if r["arm"]==d))
        for d in MODES}
    dump(OUT/"summary.json",dict(counts=by,generation_cpu_s=times,total_cpu_wall_s=time.monotonic()-start,
         contextual_cache_max_abs=diff,ddp=False,checkpoints=records))
    print("Unconditional base",by,flush=True)


if __name__=="__main__":
    main()
