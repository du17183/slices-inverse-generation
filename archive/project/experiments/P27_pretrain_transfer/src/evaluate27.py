"""Apply the frozen CPU reconstruction and score all requested samples."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io27 import HERE,PLAN,dump,read,tab
from structure_eval import init,calculate,mkdir_output

WORKERS=24


def readjson(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    stage=HERE/"runs"/str(PLAN["pilot_seed"])
    pairs={(arm,dec,i) for arm in PLAN["arms"] for dec in PLAN["decoders"] for i in range(len(PLAN["sampling_plan"]))}
    waiting=set(pairs)
    scratch=HERE/"runtime/cpu_eval"
    scratch.mkdir()
    pending={}
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=init,initargs=(scratch,)) as pool:
        while waiting or pending:
            for key in sorted(waiting):
                arm,dec,i=key
                p=stage/arm/"generation"/f"{dec}_{i}.jsonl"
                if not p.exists():
                    continue
                group=readjson(p)
                assert len(group)==PLAN["sampling_batch"] and len({r["sample_id"] for r in group})==len(group)
                out=p.with_suffix("")/"evaluation"
                mkdir_output(out)
                pending[out]=[pool.submit(calculate,(str(out),r)) for r in group]
                waiting.remove(key)
            for folder in [k for k,fs in pending.items() if all(f.done() for f in fs)]:
                recs=[f.result() for f in pending.pop(folder)]
                dump(folder/"outcomes.json",recs)
                print("STRUCT",folder.relative_to(stage),sum(r["reasonable"] for r in recs),flush=True)
            if waiting and (HERE/"logs/gpu_exit.txt").exists():
                if (HERE/"logs/gpu_exit.txt").read_text().strip()!="0":
                    dump(HERE/"logs/cpu_pending.json",sorted(waiting))
                    waiting.clear()
                elif not all((stage/arm/"generation"/f"{d}_{i}.jsonl").is_file() for arm,d,i in waiting):
                    raise FileNotFoundError(f"Incomplete GPU output for {len(waiting)} batches")
            if waiting or pending:
                time.sleep(1)
    if (HERE/"logs/cpu_pending.json").exists():
        raise RuntimeError("GPU pilot ended prematurely. Preserved completed reconstructions")
    dump(HERE/"logs/cpu_wall.json",dict(workers=WORKERS,batches=len(pairs),wall_s=time.monotonic()-started))
    analyze(stage)


def endpoint_structure(row):
    if not row["reasonable"]:
        return None
    return Structure.from_dict(read(Path(row["output_folder"])/row["structure_json"]))


def label_unique(recs):
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    by={}
    for r in recs:
        s=endpoint_structure(r)
        r["unique_valid"]=False
        if s is None:
            continue
        key=s.composition.reduced_formula
        others=by.setdefault(key,[])
        if not any(matcher.fit(s,t) and matcher.fit(t,s) for t in others):
            others.append(s)
            r["unique_valid"]=True


def summary(clip,gen_time):
    valid=[r for r in clip if r["reasonable"]]
    proxy=[r["proxy_abs_error"] for r in valid if r["proxy_abs_error"] is not None]
    eforms=[r["proxy_eform"] for r in valid if r["proxy_eform"] is not None]
    diverse=[1.-len(a&b)/len(a|b) for a,b in combinations([set(r["elements"]) for r in valid],2)]
    c=Counter(r["status"] for r in clip)
    good=sum(r["unique_valid"] for r in clip)
    n=len(clip)
    hits=sum(r["proxy_hit"] for r in clip)
    cpu=sum(float(r["wall_s"] or 0.) for r in clip)
    return dict(requests=n,syntax=sum(r["syntax_valid"] for r in clip),
        parsed=sum(r["parse_ok"] for r in clip),native_graph=sum(r["native_graph_ok"] for r in clip),
        reconstructed=sum(r["full_reconstruction"] for r in clip),reasonable=len(valid),
        reasonable_unique=good,unique_fraction=(good/len(valid) if valid else None),proxy_eligible=len(proxy),
        proxy_hits=hits,proxy_hit_rate_all=hits/n,proxy_hit_rate_reasonable=(hits/len(valid) if valid else None),
        proxy_mae=float(np.mean(proxy)) if proxy else None,proxy_mean=float(np.mean(eforms)) if eforms else None,
        element_set_jaccard=float(np.mean(diverse)) if diverse else None,
        diverse_pairs=len(diverse),mean_tokens=float(np.mean([r["content_tokens"] for r in clip])),
        unique_compositions=len({endpoint_structure(r).composition.reduced_formula for r in valid}),
        failures=dict(c),gpu_generate_s=gen_time,cpu_request_service_s=cpu,cpu_gpu_service_s=cpu+gen_time,
        reasonable_unique_per_service_min=60*good/(cpu+gen_time),
        reasonable_unique_per_gpu_min=60*good/gen_time)


def analyze(stage):
    all_predictions=[]
    data={}
    for arm in PLAN["arms"]:
        path=stage/arm/"generation"
        timed=read(path/"timing.json")["batches"]
        data[arm]={}
        for dec in PLAN["decoders"]:
            clip=[]
            for bi,goal in enumerate(PLAN["sampling_plan"]):
                p=path/f"{dec}_{bi}"/"evaluation"
                for r in read(p/"outcomes.json"):
                    eform=r.get("eform_proxy") if r["reasonable"] else None
                    if eform is not None and not math.isfinite(eform):
                        eform=None
                    delta=abs(eform-goal) if eform is not None else None
                    clip.append(dict(**r,output_folder=str(p),goal=goal,proxy_eform=eform,proxy_abs_error=delta,
                         proxy_hit=delta is not None and delta<=PLAN["target_half_width"]))
            clip.sort(key=lambda x:x["candidate_id"])
            label_unique(clip)
            totals={}
            for tag in ("all","center","low","high"):
                frame=[r for r in clip if tag=="all" or r["goal"]=={"center":-1.,"low":-1.35,"high":-.65}[tag]]
                # Compute unique rate independently within each stated target group.
                subset=[dict(r) for r in frame]
                label_unique(subset)
                gpu=sum(r["wall_s"] for r in timed if r["mode"]==dec and r["goal"] in {q["goal"] for q in frame})
                totals[tag]=summary(subset,gpu)
                if tag=="center":
                    all_predictions.extend({**r,"center_unique":r["unique_valid"]} for r in subset)
            data[arm][dec]=totals
            dump(path/f"{dec}_scored.json",clip)
    dump(stage/"generation_summary.json",data)
    paired=[]
    for comparator in ("T0","T0equal","T2","T3"):
        for dec in PLAN["decoders"]:
            df={arm:{r["candidate_id"]:r for r in all_predictions if r["model_arm"]==arm and r["arm"]==dec}
                for arm in ("T1",comparator)}
            ids=sorted(df["T1"])
            blocks=[[i for i in ids if df["T1"][i]["block"]==bi] for bi in (0,3)]
            g=np.random.default_rng(2026112711)
            for metric in ("reasonable","center_unique","proxy_hit"):
                d={i:float(df["T1"][i][metric])-float(df[comparator][i][metric]) for i in ids}
                draws=[g.choice([d[i] for i in block],size=(10000,len(block)),replace=True) for block in blocks]
                interval=np.quantile(np.concatenate(draws,axis=1).mean(1),[.025,.975])
                paired.append(dict(compare=f"T1-{comparator}",decode=dec,metric=metric,requests=len(ids),
                     delta_pp=100*float(np.mean(list(d.values()))),lo_pp=100*float(interval[0]),hi_pp=100*float(interval[1])))
    tab(stage/"generation_pair_ci.csv",paired)


if __name__=="__main__":
    run()
