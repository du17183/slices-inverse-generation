"""Recompute structural, request-paired and crystal-group statistics for P30."""
from collections import Counter,defaultdict
from itertools import combinations
import math
from pathlib import Path
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io30 import A,ARMS,B,D,HERE,MODES,P26,SEEDS,TASKS,csv_out,dump,read,rows
from mbr28 import fingerprint


def avg(values):
    return float(np.mean(values)) if len(values) else None


def value_at(r,name):
    return r.get("stage_wall",{}).get(name,0.)


def hit(r):
    if not r["reasonable"] or r.get("eform_proxy") is None:
        return False
    target=r["condition"].get("formation_energy_per_atom")
    return target is not None and abs(r["eform_proxy"]-target)<=D["hit_half_width"]


class Structures:
    def __init__(self,records):
        self.ref=defaultdict(list)
        self.cache={}
        self.match=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
        comps={r["composition"] for r in records if r["reasonable"]}
        for r in rows(P26/"reports/P26_dataset_A_manifest.csv"):
            if r["Split"]=="train" and r["Composition"] in comps:
                self.ref[r["Composition"]].append(Structure.from_str(r["CIF"],fmt="cif"))

    def profile(self,record):
        k=record["sample_id"]
        if k not in self.cache:
            raw=Path(record["evidence_dir"])/record["structure_json"]
            structure=Structure.from_dict(read(raw))
            novel=not self.match_any(structure,self.ref[record["composition"]])
            self.cache[k]=(structure,novel,fingerprint(structure))
        return self.cache[k]

    def match_any(self,s,pool):
        return any(self.match.fit(s,x) and self.match.fit(x,s) for x in pool)

    def collect(self,valid):
        accepted=defaultdict(list)
        is_unique=[]
        novel=[]
        fprints=[]
        for r in sorted(valid,key=lambda r:(r["task"],r["train_seed"],r["candidate_id"],r["sample_id"])):
            st,new,fp=self.profile(r)
            pool=accepted[r["composition"]]
            if not self.match_any(st,pool):
                pool.append(st)
                is_unique.append(r["sample_id"])
                fprints.append(fp)
                if new:
                    novel.append(r["sample_id"])
        if len(fprints)>1:
            f,c,v=map(np.asarray,zip(*fprints))
            logv=np.log(v)
            s=np.clip(.75*(f@f.T)+.15*(c@c.T)+.10*np.exp(-abs(logv[:,None]-logv[None,:])),0,1)
            div=float((1.-s[np.triu_indices(len(fprints),1)]).mean())
        else:
            div=None
        jaccard=avg([1-len(a&b)/len(a|b) for a,b in combinations([set(r["elements"]) for r in valid],2)])
        return is_unique,novel,jaccard,div


def summarize(rr,matcher):
    start=time.monotonic()
    cpu_start=time.process_time()
    n=len(rr)
    valid=[r for r in rr if r["reasonable"]]
    unique,novel,comp_div,geo_div=matcher.collect(valid)
    errors=[abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"]) for r in valid
            if r.get("eform_proxy") is not None and "formation_energy_per_atom" in r["condition"]]
    lengths=[r["first_eos"] for r in rr if r["first_eos"] is not None]
    eform_total=sum("formation_energy_per_atom" in r["condition"] for r in rr)
    eform_reasonable=sum("formation_energy_per_atom" in r["condition"] for r in valid)
    return dict(requests=n,reasonable=len(valid),unique=len(unique),unique_ids=unique,novel_unique=len(novel),
                novel_ids=novel,composition_distance=comp_div,structural_distance=geo_div,
                actual_compositions=dict(Counter(r["composition"] for r in valid)),
                target_systems=dict(Counter(r["target_system"] for r in rr)),property_mae=avg(errors),
                property_denominator=len(errors),hits=sum(map(hit,rr)),eform_request_denominator=eform_total,
                eform_reasonable_denominator=eform_reasonable,
                syntax=sum(r["syntax_valid"] for r in rr),parsed=sum(r["parse_ok"] for r in rr),
                native=sum(r["native_graph_ok"] for r in rr),reconstructed=sum(r["full_reconstruction"] for r in rr),
                eos_at=avg(lengths),eos_present=len(lengths),eos_legal=sum(r["eos_prefix_legal"]
                and r["readout_status"]=="OK" for r in rr),early=sum(r["early_eos_uncovered"] for r in rr),
                dead=sum(r["dead_step"] is not None for r in rr),n_masked=sum(r["masked_steps"] for r in rr),
                n_blocked=sum(r["changed_top_choice"] for r in rr),
                eos_rejected=sum(len(r["eos_rejected_steps"]) for r in rr),
                cpu_wall_sum=sum(r.get("wall_s") or 0 for r in rr),
                cpu_process_s=sum(r["worker_cpu_s"] for r in rr)+time.process_time()-cpu_start,
                wait_s=sum(r["queue_wait_s"] for r in rr),pattern=dict(Counter(r["status"] for r in rr)),
                parser_s=sum(value_at(r,"parse_s")+value_at(r,"graph_s") for r in rr),
                reconstruct_s=sum(value_at(r,"reconstruct_s") for r in rr),
                match_wall_s=time.monotonic()-start)


def diff_boot(x,y,blocks):
    assert len(x)==len(y)==len(blocks)
    x=np.array(x,dtype=float)
    y=np.array(y,dtype=float)
    stat=x-y
    rng=np.random.default_rng(D["statistics_seed"])
    result=np.zeros(D["bootstrap"])
    mask=defaultdict(list)
    for j,block in enumerate(blocks):
        mask[block].append(j)
    for group in mask.values():
        ix=rng.choice(group,(D["bootstrap"],len(group)),replace=True)
        result+=stat[ix].sum(1)
    ci=np.quantile(result/len(stat),[.025,.975]).tolist()
    return dict(diff=float(stat.mean()),ci=ci,n=len(stat))


def compare(left,right,unique_a,unique_b):
    key=lambda r:(r["task"],r["train_seed"],r["block"],r["candidate_id"])
    aa,bb=sorted(left,key=key),sorted(right,key=key)
    assert list(map(key,aa))==list(map(key,bb))
    assert all((a["condition"],a["target_system"],a["rng_seed"])==(b["condition"],b["target_system"],b["rng_seed"])
               for a,b in zip(aa,bb,strict=True))
    blocks=[key(r)[:-1] for r in aa]
    return dict(
        reasonable=diff_boot([r["reasonable"] for r in aa],[r["reasonable"] for r in bb],blocks),
        unique=diff_boot([r["sample_id"] in unique_a for r in aa],[r["sample_id"] in unique_b for r in bb],blocks),
        early=diff_boot([r["early_eos_uncovered"] for r in aa],[r["early_eos_uncovered"] for r in bb],blocks),
        hits=diff_boot(list(map(hit,aa)),list(map(hit,bb)),blocks))


def a_stats():
    rec={arm:read(A/"runs"/arm/"outcomes.json") for arm in ARMS}
    assert all(len(rr)==300 and len({r["sample_id"] for r in rr})==300 for rr in rec.values())
    all_rows=sum(rec.values(),[])
    assert len({r["sample_id"] for r in all_rows})==1800
    scan=Structures(all_rows)
    total={}
    subsets={}
    perf={}
    timers={r["arm"]:r for r in read(A/"data/pipeline_receipt.json")["parts"]}
    for ar,rr in rec.items():
        start=time.monotonic()
        item=summarize(rr,scan)
        m=rows(A/"runs"/ar/"gpu_batches.csv")
        mask=sum(float(r["mask_cpu_s"]) for r in m)
        updates=sum(float(r["update_cpu_s"]) for r in m)
        g=sum(float(r["wall_s"]) for r in m)
        total[ar]=item
        pipeline=timers[ar]["pipeline_s"]+(time.monotonic()-start)
        cost=(timers[ar]["pipeline_s"]+D["cpu_hour_weight"]*(item["cpu_process_s"]+mask+updates))/3600
        tokens=sum(int(r["calculated_row_tokens"]) for r in m)
        useful=sum((r["first_eos"]+1 if r["first_eos"] is not None else len(r["token_ids"])) for r in rr)
        perf[ar]=dict(gpu_generation_s=g,pipeline_wall_s=pipeline,q_valid=item["reasonable"]/pipeline,
            q_unique=item["unique"]/pipeline,q_cost=item["unique"]/cost,cost_h=cost,
            samples_per_gpu_s=len(rr)/g,calculated_tokens_per_gpu_s=tokens/g,useful_tokens_per_gpu_s=useful/g,
            checks=int(sum(int(r["checks"]) for r in m)),mask_s=mask,update_s=updates,
            peak_allocated=max(int(x["peak_allocated"]) for x in m),
            peak_reserved=max(int(x["peak_reserved"]) for x in m))
        subsets[ar]={str(name):dict(requests=len(frame),reasonable=sum(x["reasonable"] for x in frame),
                        unique=sum(x["sample_id"] in set(item["unique_ids"]) for x in frame))
                      for name,frame in [(s,[x for x in rr if x["train_seed"]==s]) for s in SEEDS]+
                      [(t,[x for x in rr if x["task"]==t]) for t in TASKS]+
                      [(f"{t}:{s}",[x for x in rr if (x["task"],x["train_seed"])==(t,s)]) for t in TASKS for s in SEEDS]}
    comps={}
    pairs=(("C1","C0"),("N1","C0"),("N2","N1"),("C2","N2"),("C2","C0"),("C3","C2"))
    for a,b in pairs:
        ua,ub=set(total[a]["unique_ids"]),set(total[b]["unique_ids"])
        comps[f"{a}-{b}"]=compare(rec[a],rec[b],ua,ub)
    return dict(metrics=total,subgroups=subsets,performance=perf,contrasts=comps)


def validation(rows_):
    n=len(rows_)
    total=sum(r["targets"] for r in rows_)
    e=np.array([r["calibration"] for r in rows_],dtype=float).sum(axis=0)
    ece=np.abs(e[:,1]-e[:,2]).sum()/total
    return dict(groups=n,targets=total,full_nll=sum(r["nll_sum"] for r in rows_)/total,
        eos_nll=avg([r["eos_nll"] for r in rows_]),eos_top1=avg([r["eos_top1"] for r in rows_]),
        margin=avg([r["eos_margin"] for r in rows_]),ece=float(ece),
        brier=sum(r["brier_numerator"] for r in rows_)/total,
        terminal_brier=avg([r["eos_positive_brier"] for r in rows_]),
        nonterminal_argmax=sum(r["nonterminal_eos_argmax"] for r in rows_))


def val_comp(left,right,category):
    a={r["group"]:r for r in left if category is None or r["difficulty"]==category}
    b={r["group"]:r for r in right if category is None or r["difficulty"]==category}
    assert a.keys()==b.keys()
    ids=sorted(a)
    return diff_boot([a[k]["eos_nll"] for k in ids],[b[k]["eos_nll"] for k in ids],[0]*len(ids))


def b_stats():
    rec={}
    arms=D["B_arms"]
    for s in SEEDS:
        for a in arms:
            path=B/"runs"/str(s)/a
            outcomes=read(path/"evaluation/outcomes.json")
            assert len(outcomes)==200
            for m in MODES:
                rec[s,a,m]=[r for r in outcomes if r["arm"]==m]
    all_rows=sum(rec.values(),[])
    assert len({r["sample_id"] for r in all_rows})==1800
    scan=Structures(all_rows)
    metrics={}
    pairs=(("S2","S0"),("S2","S1"),("S1","S0"))
    vals={}
    final={}
    training={}
    val_diff={}
    contrasts={}
    for s in SEEDS:
        for a in arms:
            k=f"{s}:{a}"
            path=B/"runs"/str(s)/a
            m=rows(path/"gpu_batches.csv")
            for dec in MODES:
                q=summarize(rec[s,a,dec],scan)
                q["gpu_s"]=sum(float(r["wall_s"]) for r in m if r["decoder"]==dec)
                q["unique_per_serial_service_min"]=60*q["unique"]/(q["gpu_s"]+q["cpu_wall_sum"])
                metrics[f"{k}:{dec}"]=q
            training[k]=read(path/"train_receipt.json")
            vals[k]={}
            for step in D["validation_updates"]:
                samples=read(path/f"val_{step:03d}.json")
                if step==D["updates"]:
                    final[s,a]=samples
                vals[k][str(step)]={d:validation([r for r in samples if r["difficulty"]==d or d=="all"])
                                   for d in ("all","easy","medium","hard")}
        for a,b in pairs:
            vv={g if g else "all":val_comp(final[s,a],final[s,b],g)
                for g in (None,"easy","medium","hard")}
            val_diff[f"{s}:{a}-{b}"]=vv
            for m in MODES:
                qa=metrics[f"{s}:{a}:{m}"]
                qb=metrics[f"{s}:{b}:{m}"]
                contrasts[f"{s}:{a}-{b}:{m}"]=compare(rec[s,a,m],rec[s,b,m],set(qa["unique_ids"]),set(qb["unique_ids"]))
    pooled={}
    for a,b in pairs:
        joined_a=[]
        joined_b=[]
        for s in SEEDS:
            left={r["group"]:r["eos_nll"] for r in final[s,a]}
            right={r["group"]:r["eos_nll"] for r in final[s,b]}
            assert left.keys()==right.keys()
            ids=sorted(left)
            joined_a.append([left[k] for k in ids])
            joined_b.append([right[k] for k in ids])
        pooled[a+"-"+b]=diff_boot(np.mean(joined_a,axis=0),np.mean(joined_b,axis=0),[0]*len(ids))
    return dict(generation=metrics,training=training,validation=vals,validation_diffs=val_diff,
                validation_pooled=pooled,generation_diffs=contrasts)


def main(stage):
    records=a_stats() if stage=="A" else b_stats()
    dump(HERE/"data"/f"{stage}_statistics.json",records)
    print(stage,"statistics PASS",flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("A","B"))
    main(p.parse_args().stage)
