"""Reconstruct the independently generated FUDGE arms, and score offline reranking."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time

import numpy as np

from io28 import HERE,ROOT,MODES,PLAN,CENTER,HALF,STOI,BOS,rows,read,dump,csv_out
from structure_eval import init,calculate,mkdir_output
from reaudit28 import stats,unavailable

CON=read(HERE/"config/fudge_run.json")


def rank_f0(rows_):
    import torch
    from fudge28 import guide_info,log_mass
    from prefix28 import pack,gaussian,norm_group
    t=time.monotonic()
    d,info=guide_info("cpu")
    with torch.inference_mode():
        result=[]
        for r in rows_:
            if r["readout_status"]!="OK":
                result.append(dict(sample_id=r["sample_id"],log_probability=None))
                continue
            prefix=r["token_ids"][:r["first_eos"]]
            qs=prefix[:max(1,math.floor(.9*len(prefix)))]
            x,l=pack([[BOS,*qs]])
            m,s=gaussian(d(x,l))
            m=m*info["train_sd"]+info["train_mean"]
            s=s*info["train_sd"]*info["calibration"][norm_group(len(qs))]["sigma_factor"]
            result.append(dict(sample_id=r["sample_id"],log_probability=float(log_mass(m,s))))
    return result,time.monotonic()-t


def main(mode):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    here=HERE/"data"/mode
    rr=read(here/"raw_samples.json")
    pairs=defaultdict(list)
    for r in rr:
        pairs[r["model_arm"],r["arm"]].append(r)
    q=[]
    done=[]
    for (arm,dec),rec in pairs.items():
        p=here/arm/dec
        mkdir_output(p)
        for r in rec:
            r["evidence_dir"]=str(p)
            if r["readout_status"]!="OK":
                done.append(unavailable(r,r["readout_status"]))
            else:
                q.append((str(p),r))
    scratch=HERE/"runtime"/f"{mode}_scratch"
    scratch.mkdir()
    with ProcessPoolExecutor(max_workers=20 if mode=="fudge_gpu" else 6,initializer=init,initargs=(scratch,)) as work:
        done.extend(work.map(calculate,q))
    # Marginal structure novelty is against the pristine model's two training domains,
    # which are compared only where compositions are present.
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from io28 import P26,P27
    refs=defaultdict(list)
    valid=[r for r in done if r["reasonable"]]
    comp={r["composition"] for r in valid}
    frozenP14=(HERE/"data"/"locked_candidate_pool.json").exists()
    for r in rows(P26/"reports/P26_dataset_A_manifest.csv"):
        if r["Split"]=="train" and r["Composition"] in comp:
            refs["P14",r["Composition"]].append(Structure.from_str(r["CIF"],fmt="cif"))
    pretrain_path=P27/"data_manifest/B_external_train.csv"
    pretrain={f["Structure_ID"] for f in rows(pretrain_path)}
    fingerprints={r["Structure_ID"]:r["Composition"] for r in rows(P26/"reports/P26_dataset_B_manifest.csv")
                  if r["Structure_ID"] in pretrain and r["Composition"] in comp}
    raw_mp=rows(ROOT/"repositories/SLICES/data/mp20/train.csv")
    for k,c in fingerprints.items():
        refs["P27",c].append(Structure.from_str(raw_mp[int(k.split(":")[-1])]["cif"],fmt="cif"))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for r in valid:
        group="P14" if r["model_arm"]=="P14_conditional" else "P27"
        st=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
        r["novel_to_train"]=not any(matcher.fit(st,o) and matcher.fit(o,st) for o in refs[group,r["composition"]])
    dump(here/"outcomes.json",done)
    metrics={}
    for k in pairs:
        a,m=k
        frame=sorted([r for r in done if (r["model_arm"],r["arm"])==k],key=lambda r:r["candidate_id"])
        assert len(frame)==len(pairs[k])
        general=stats(frame)
        general["novel_reasonable"]=sum(r.get("novel_to_train",False) for r in frame)
        general["by_sampling_block"]={str(b):stats([r for r in frame if r["phase"]==b])
                                      for b in sorted({r["phase"] for r in frame})}
        metrics[f"{a}:{m}"]=general
    receipt=dict(n=len(rr),metrics=metrics,cpu_wall_s=time.monotonic()-start,
                 engineering_pass=(len(done)==len(rr) and sum(r["reasonable"] for r in done)>=2))
    if mode=="fudge_gpu":
        import torch
        torch.set_num_threads(2)
        ranking=[]
        set_report=[]
        for dec in MODES:
            base=[r for r in done if r["model_arm"]=="F0" and r["arm"]==dec]
            ps,dt=rank_f0(base)
            ranking.extend({**r,"decoder":dec} for r in ps)
            score={r["sample_id"]:r["log_probability"] for r in ps}
            arranged=sorted(base,key=lambda r:(score[r["sample_id"]] is None,
                       -(score[r["sample_id"]] or 0),r["candidate_id"]))
            for k in (5,10):
                for arm in ("F0",CON["primary_arm"],"F4"):
                    ss=arranged[:k] if arm=="F4" else sorted(
                        [r for r in done if r["model_arm"]==arm and r["arm"]==dec],
                        key=lambda r:r["candidate_id"])[:k]
                    result=stats(ss)
                    set_report.append(dict(decoder=dec,k=k,arm=arm,scorer_cpu_s=dt if arm=="F4" else 0.,**result))
        csv_out(here/"F4_ranked_ids.csv",ranking)
        dump(here/"F4_subsets.json",set_report)
    dump(here/"evaluation_receipt.json",receipt)
    print(mode,"evaluation",len(done),{k:(v["reasonable"],v["hits"]) for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fudge_cpu_smoke","fudge_gpu"))
    main(p.parse_args().stage)
