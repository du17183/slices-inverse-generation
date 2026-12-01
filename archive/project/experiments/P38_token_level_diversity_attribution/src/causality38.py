"""Prefix-cluster paired analysis with an independent-suffix redraw on F0."""
from collections import Counter,defaultdict
import math

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher

from core38 import DATA,HERE,PRIMARY,RUN,csv_out,digest,dump,read,seed_for,write_lines
from geometry38 import from_file,match,metric,profile
from stages38 import fdr


def mean(x):
    used=[u for u in x if u is not None and np.isfinite(u)]
    return float(np.mean(used)) if used else None


def compare(a,b,st,fp,matcher):
    if not a["reasonable"] or not b["reasonable"]:
        return None,None,None
    ia,ib=a["sample_id"],b["sample_id"]
    dd,aa=metric([fp[ia]],[fp[ib]])
    d=float(dd[0,0])
    angle=float(aa[0,0]) if np.isfinite(aa[0,0]) else None
    equal=match(matcher,st[ia],st[ib])
    return d,angle,equal


def estimate(records,kind,metric_name):
    data=defaultdict(list)
    for s in records:
        v=s[metric_name]
        if v is not None:
            data[s["checkpoint"]].append(v)
    if not data:
        return dict(n=0,checkpoint_n=0,mean=None,ci=None,p=None,by_checkpoint={})
    n=sum(map(len,data.values()))
    rng=np.random.default_rng(seed_for("CF-bootstrap",kind,metric_name))
    m=5000
    vals=np.zeros(m)
    for a in data.values():
        a=np.asarray(a)
        vals+=a[rng.integers(len(a),size=(m,len(a)))].sum(1)
    vals=vals/n
    p=min(1.,2*min((1+(vals<=0).sum())/(m+1),(1+(vals>=0).sum())/(m+1)))
    return dict(n=n,checkpoint_n=len(data),mean=float(sum(sum(a) for a in data.values())/n),
             ci=np.quantile(vals,[.025,.975]).tolist(),p=p,by_checkpoint=
             {k:dict(n=len(v),mean=mean(v)) for k,v in data.items()})


def main():
    manifest=read(DATA/"counterfactual_selection.json")
    measured=read(DATA/"intervention_receipt.json")
    by_prefix=defaultdict(dict)
    all_rows=[]
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    structures={}
    fingerprints={}
    for block in measured["events"]:
        parent=RUN/"intervention"/block["checkpoint"]
        original=HERE/block["raw"]
        assert digest(original)==block["raw_sha"]
        outcomes=read(parent/"outcomes.json")
        assert len(outcomes)==block["requests"]
        for r in outcomes:
            by_prefix[r["prefix_id"]][r["action_role"],r["replicate"]]=r
            all_rows.append(r)
            if r["reasonable"]:
                st=from_file(r)
                structures[r["sample_id"]]=st
                fingerprints[r["sample_id"]]=profile(st)
    assert len(all_rows)==len({r["sample_id"] for r in all_rows})==manifest["planned_branches"]
    assert len(by_prefix)==len(manifest["positions"])
    pair_records=[]
    effects=[]
    summaries={}
    for target in manifest["positions"]:
        cache=by_prefix[target["prefix_id"]]
        assert len(cache)==2*(1+len(target["alternatives"]))
        ref0,ref1=cache["F0",0],cache["F0",1]
        same_action_d,same_action_a,redraw_equivalent=compare(ref0,ref1,structures,fingerprints,matcher)
        per=[]
        for i,v in enumerate(target["alternatives"],start=1):
            for k in range(2):
                a=cache[f"F{i}",k]
                f=cache["F0",k]
                other=cache["F0",1-k]
                assert a["cf_seed"]==f["cf_seed"]!=other["cf_seed"]
                assert target["seeds"][k]==a["cf_seed"] and a["action"]==v
                assert f["reconstruction_seed"]==a["reconstruction_seed"]
                own,own_angle,eq=compare(a,f,structures,fingerprints,matcher)
                crossed,cross_angle,cross_eq=compare(a,other,structures,fingerprints,matcher)
                excess=None if crossed is None or same_action_d is None else crossed-same_action_d
                excess_angle=None if cross_angle is None or same_action_a is None else cross_angle-same_action_a
                s=dict(prefix_id=a["prefix_id"],category=a["category"],checkpoint=a["checkpoint"],
                       alternative=a["sample_id"],reference=f["sample_id"],independent_reference=other["sample_id"],
                       alternative_token=a["action"],reference_token=f["action"],
                       reference_prob=f["c2_probability"][str(f["action"])],
                       alternative_prob=a["c2_probability"][str(a["action"])],
                       alternative_raw_prob=a["original_probability"][str(a["action"])],
                       seed=a["cf_seed"],nested_repeat=k,alternative_reconstructed=a["full_reconstruction"],
                       alternative_reasonable=a["reasonable"],reference_reasonable=f["reasonable"],
                       status=a["status"],ref_status=f["status"],dead_step=a["dead_step"],generated_positions=
                       a["first_eos"]+1 if a["first_eos"] is not None else len(a["token_ids"]),
                       reasonable_delta=int(a["reasonable"])-int(f["reasonable"]),
                       direct=own,direct_angle=own_angle,direct_equal=eq,cross=crossed,cross_equal=cross_eq,
                       redraw=same_action_d,redraw_equal=redraw_equivalent,excess=excess,angle_excess=excess_angle,
                       quality_weighted_excess=(crossed or 0)-(same_action_d or 0))
                per.append(s)
                pair_records.append(s)
        effects.append(dict(prefix_id=target["prefix_id"],category=target["category"],checkpoint=target["checkpoint"],
            branches=len(cache),paired_alternatives=len(per),valid_pairs=sum(r["direct"] is not None for r in per),
            complete_triples=sum(r["excess"] is not None for r in per),**{k:mean([r[k] for r in per]) for k in
                ("reasonable_delta","direct","redraw","direct_equal","redraw_equal","cross","excess","angle_excess","quality_weighted_excess")}))
    for kind in PRIMARY:
        rr=[r for r in effects if r["category"]==kind]
        branch=[r for r in all_rows if r["category"]==kind]
        pair=[r for r in pair_records if r["category"]==kind]
        stats={n:estimate(rr,kind,n) for n in ("reasonable_delta","direct","redraw","direct_equal","redraw_equal",
               "cross","excess","angle_excess","quality_weighted_excess")}
        summaries[kind]=dict(prefixes=len(rr),checkpoint_n=len({r["checkpoint"] for r in rr}),branches=len(branch),
            reasonable=sum(r["reasonable"] for r in branch),reconstructed=sum(r["full_reconstruction"] for r in branch),
            bad_alternatives=sum(not r["alternative_reasonable"] for r in pair),branch_status=Counter(r["status"] for r in branch),
            interventions_paired_equal=sum(r["direct_equal"] is True for r in pair),
            interventions_valid_pairs=sum(r["direct"] is not None for r in pair),
            metric=stats)
    keys=[k for k in PRIMARY if summaries[k]["metric"]["excess"]["p"] is not None]
    adjusted=fdr([summaries[k]["metric"]["excess"]["p"] for k in keys]) if keys else []
    for k in PRIMARY:
        row=summaries[k]
        geo=row["metric"]["excess"]
        reasonable=row["metric"]["reasonable_delta"]
        angle=row["metric"]["angle_excess"]
        q=float(adjusted[keys.index(k)]) if k in keys else None
        keep=geo["n"]>=12 and geo["checkpoint_n"]>=6 and geo["mean"]>=.025 and geo["ci"][0]>0 and q<.05 and (
            angle["mean"] is not None and angle["mean"]>=0) and reasonable["mean"]>=-.10 and reasonable["ci"][0]>=-.15
        row.update(adjusted_q=q,passes_p39=bool(keep))
    output=dict(by_event=summaries,total_branches=len(all_rows),total_prefixes=len(effects),
                reasonable=sum(r["reasonable"] for r in all_rows),failures=Counter(r["status"] for r in all_rows if not r["reasonable"]),
                passed=[k for k,v in summaries.items() if v["passes_p39"]])
    csv_out(DATA/"counterfactual_pair_results.csv",pair_records)
    csv_out(DATA/"counterfactual_prefix_results.csv",effects)
    keysrows=[]
    for r in all_rows:
        copy={k:r.get(k) for k in ("sample_id","prefix_id","category","checkpoint","action_role","action",
             "replicate","cf_seed","reconstruction_seed","dead_step","status","reasonable",
             "full_reconstruction","structure_json","evidence_dir","first_eos","wall_s")}
        keysrows.append(copy)
    csv_out(DATA/"counterfactual_per_branch.csv",keysrows)
    sids=list(fingerprints)
    fp=[fingerprints[s] for s in sids]
    if fp:
        rd,el,vol,ang=map(np.asarray,zip(*fp,strict=True))
        np.savez(DATA/"counterfactual_fingerprints.npz",sample_id=sids,rdf=rd,element=el,volume=vol,angle=ang)
    dump(DATA/"counterfactual_analysis.json",output)
    print("Counterfactual",output["total_branches"],output["total_prefixes"],output["passed"],flush=True)


if __name__=="__main__":
    main()
