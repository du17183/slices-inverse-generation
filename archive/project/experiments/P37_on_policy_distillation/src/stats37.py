"""Paired condition-group inference and structure-group diversity for P37."""
import time
from collections import Counter,defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist

from common37 import HERE,DATA,RUN,P36,PLAN,EOS,VOCAB,STOI,WINDOW,seed37,read,dump,digest,csv_out
from labels36 import StructIndex
from mbr28 import fingerprint
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from structures26 import composition_key

ARMS=("K0","K1","K2","K3","K4")
MODES=("C0","C2")


def ratio_boot(n,d,draws):
    a,b=draws@n,draws@d
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)


def paired(x,y,metric,exposure=None):
    k=lambda r:r["condition_id"]
    aa,bb=defaultdict(list),defaultdict(list)
    for r in x:
        aa[k(r)].append(r)
    for r in y:
        bb[k(r)].append(r)
    ids=sorted(aa)
    assert ids==sorted(bb)
    def clean(pool):
        n=np.array([sum(rr[metric] for rr in pool[g]) for g in ids])
        d=np.array([sum(rr[exposure] for rr in pool[g]) if exposure else len(pool[g]) for g in ids])
        assert d.sum()>0
        return n,d
    an,ad=clean(aa)
    bn,bd=clean(bb)
    rng=np.random.default_rng(seed37("paired",len(ids)))
    draws=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=PLAN["bootstrap_draws"])
    a,b=an.sum()/ad.sum(),bn.sum()/bd.sum()
    x,y=ratio_boot(an,ad,draws),ratio_boot(bn,bd,draws)
    rd=np.divide(x-y,y,out=np.full_like(y,np.nan),where=y>0)
    relci=[float(t) for t in np.nanquantile(rd,[.025,.975])] if np.isfinite(rd).any() else None
    return dict(left=float(a),right=float(b),delta=float(a-b),relative=float((a-b)/b) if b else None,
                ci=[float(t) for t in np.nanquantile(x-y,[.025,.975])],relative_ci=relci,
                groups=len(ids),base_nonzero_draws=int(np.isfinite(rd).sum()))


def unique_boot(dist,seed):
    n=len(dist)
    if n<2:
        return np.empty(0)
    rg=np.random.default_rng(seed)
    results=[]
    for i in range(0,PLAN["bootstrap_draws"],250):
        count=min(250,PLAN["bootstrap_draws"]-i)
        w=rg.multinomial(n,np.full(n,1/n),size=count)
        dn=w.sum(1)**2-(w*w).sum(1)
        numer=np.einsum("bi,ij,bj->b",w,dist,w,optimize=True)
        results.extend(np.divide(numer,dn,out=np.full(count,np.nan),where=dn!=0))
    return np.asarray(results)


class Geometry:
    def __init__(self):
        self.ref=StructIndex()
        self.teacher_exact=set()
        self.teacher_refs=defaultdict(list)
        admitted={r["sample_id"] for r in read(P36/"data/teacher_candidate_manifest.json") if r["D1"]}
        for x in read(P36/"runs/teacher/outcomes.json"):
            if x["sample_id"] in admitted:
                self.teacher_exact.add(x["slices"])
                if x["full_reconstruction"]:
                    old=P36/x["evidence_dir"]/x["structure_json"]
                    obj=Structure.from_dict(read(old))
                    self.teacher_refs[composition_key(obj.composition)].append(obj)

    def same(self,s,r):
        return self.ref.match.fit(s,r) and self.ref.match.fit(r,s)

    def eval(self,arm,mode):
        t0=time.monotonic()
        root=RUN/"evaluation"/arm/mode
        outcome=sorted(read(root/"outcomes.json"),key=lambda r:r["candidate_id"])
        assert len(outcome)==128 and len({x["candidate_id"] for x in outcome})==128
        by_tape=defaultdict(list)
        for r in outcome:
            by_tape[r["tape"]].append(r)
        sd={}
        parts=defaultdict(lambda:dict(n=0,mass=0.,jsd=0.,illegal_action=0))
        for file,values in by_tape.items():
            assert all(row["tape_sha"]==values[0]["tape_sha"] for row in values)
            with np.load(root/file,allow_pickle=False) as table:
                ill=table["illegal"]
                js=table["jsd"]
                kl=table["fkl"]
                for r in values:
                    n=r["teacher_positions"]
                    x=r["offset"]
                    val=ill[x:x+n]
                    j=js[x:x+n]
                    assert len(val)==len(r["prefix_states"])==n
                    assert table["sampled_ids"][x:x+n].tolist()==r["raw_generated_ids"][:n]
                    assert np.isfinite(val).all() and np.isfinite(j).all()
                    sd[r["candidate_id"]]=dict(illegal_total=float(val.sum()),JSD_total=float(j.sum()),
                       FKL_total=float(kl[x:x+n].sum()),teacher_positions=n)
                    for t,(m,obj,state) in enumerate(zip(val,j,r["prefix_states"],strict=True)):
                        label=state["phase"],"0–31" if t<32 else "32–95" if t<96 else "96–191" if t<192 else "192+"
                        p=parts[label]
                        p["n"]+=1
                        p["mass"]+=float(m)
                        p["jsd"]+=float(obj)
                        p["illegal_action"]+=int(bool(r["first_violation"] and r["first_violation"]["position"]==t))
        seen=defaultdict(list)
        comp,systems,crystal_system=Counter(),Counter(),Counter()
        elems=[]
        fprints=[]
        results=[]
        for row in outcome:
            sid=row["sample_id"]
            r=dict(sample_id=sid,condition_id=row["condition_id"],request_id=row["request_id"],
                   candidate_id=row["candidate_id"],reasonable=row["reasonable"],reconstructed=row["full_reconstruction"],
                   syntax=row["syntax_valid"],parsed=row["parse_ok"],native_graph=row["native_graph_ok"],
                   failure=row["status"],violation=row["first_violation"] is not None,
                   reason=row["first_violation"]["reason"] if row["first_violation"] else None,
                   first_violation_pos=row["first_violation"]["position"] if row["first_violation"] else None,
                   empty=row["empty_at"] is not None,early_eos=bool(row["early_eos_uncovered"]),
                   eos_pos=row["first_eos"],unique=False,novel=False,novel_teacher=False,proxy_hit=False,
                   proxy_eval=False,proxy_error_sum=0.0,**sd[row["candidate_id"]])
            if r["reasonable"]:
                s=Structure.from_dict(read(HERE/row["evidence_dir"]/row["structure_json"]))
                key=composition_key(s.composition)
                comp[s.composition.reduced_formula]+=1
                try:
                    analyzer=SpacegroupAnalyzer(s,symprec=0.1)
                    systems[analyzer.get_space_group_number()]+=1
                    crystal_system[analyzer.get_crystal_system()]+=1
                except (ValueError,RuntimeError,TypeError):
                    systems["unknown"]+=1
                    crystal_system["unknown"]+=1
                elems.append(set(row["elements"]))
                if not any(self.same(s,z) for z in seen[key]):
                    r["unique"]=True
                    train,ambig=self.ref.compare(s,"train")
                    r["novel"]=not(train or ambig)
                    r["novel_teacher"]=r["novel"] and row["slices"] not in self.teacher_exact and not any(
                        self.same(s,z) for z in self.teacher_refs[key])
                    seen[key].append(s)
                    fprints.append(fingerprint(s))
                if row.get("eform_proxy") is not None:
                    error=abs(row["eform_proxy"]-row["condition"]["formation_energy_per_atom"])
                    r.update(proxy_eval=True,proxy_error_sum=error,proxy_hit=error<=PLAN["hit_half_width"])
            results.append(r)
        num=len(results)
        reasonable=sum(x["reasonable"] for x in results)
        successful=sum(x["proxy_hit"] for x in results)
        evaluated=sum(x["proxy_eval"] for x in results)
        denom=sum(r["teacher_positions"] for r in results)
        geo,geo_ci,resamples=None,None,np.empty(0)
        if len(fprints)>1:
            f,c,v=map(np.asarray,zip(*fprints))
            lv=np.log(v)
            D=1-np.clip(.75*(f@f.T)+.15*(c@c.T)+.10*np.exp(-abs(lv[:,None]-lv[None,:])),0,1)
            geo=float(D[np.triu_indices(len(fprints),1)].mean())
            resamples=unique_boot(D,seed37("geometry",arm,mode))
            geo_ci=[float(t) for t in np.nanquantile(resamples,[.025,.975])]
        generation=read(root/"generation.json")
        cpu=read(root/"cpu_timing.json")
        met=dict(arm=arm,mode=mode,requests=num,
            **{m:sum(r[m] for r in results) for m in ("reasonable","reconstructed","syntax","parsed","native_graph","violation",
                "empty","unique","novel","novel_teacher","early_eos")},
            geom=geo,geom_ci=geo_ci,
            comp_jaccard=float(np.mean([1-len(a&b)/len(a|b) for a,b in combinations(elems,2)])) if len(elems)>1 else None,
            proxy_hits=successful,proxy_n=evaluated,proxy_mae=sum(r["proxy_error_sum"] for r in results)/evaluated if evaluated else None,
            proxy_hit_rate=successful/num,proxy_hit_reasonable=successful/reasonable if reasonable else None,
            mean_illegal=sum(r["illegal_total"] for r in results)/denom,jsd=sum(r["JSD_total"] for r in results)/denom,
            fkl=sum(r["FKL_total"] for r in results)/denom,
            n_teacher=denom,mean_prefix=denom/num,
            observed_EOS=sum(r["eos_pos"] is not None for r in results),
            mean_EOS=float(np.mean([r["eos_pos"] for r in results if r["eos_pos"] is not None])),
            composition=comp,crystal_system=crystal_system,symmetry_space_group={str(k):v for k,v in systems.items()},
            failure_summary=Counter(r["failure"] for r in results),violation_type=Counter(r["reason"] or "none" for r in results),
            decode_gpu_s=generation["decode_s"],parser_s=generation["parser_s"],teacher_diag_s=generation["teacher_diag_s"],
            cpu_wall_s=cpu["wall_s"],cpu_service_s=cpu["cpu_service_s"],
            reconstruction_s=sum(row.get("stage_wall",{}).get("reconstruct_s",0) for row in outcome),
            combined_observed_wall=cpu["queue_wall_from_sample_s"],construction_dedup_s=time.monotonic()-t0,
            c2_top1_interventions=sum(q["raw_argmax_blocked"] for q in generation["batch_clock"]) if mode=="C2" else None)
        met["end_to_end_unique_per_min"]=60*met["unique"]/(met["decode_gpu_s"]+met["cpu_wall_s"]+met["construction_dedup_s"])
        dump(root/"pair_ready_outcomes.json",results)
        slopes=[dict(phase=k[0],prefix_length=k[1],mean_illegal=v["mass"]/v["n"],mean_jsd=v["jsd"]/v["n"],**v)
                    for k,v in sorted(parts.items())]
        return met,results,resamples,slopes


def run():
    geom=Geometry()
    metrics,pair,geo={},{},{}
    prefix_bins={}
    for a in ARMS:
        for m in MODES:
            key=a+":"+m
            metrics[key],pair[key],geo[key],prefix_bins[key]=geom.eval(a,m)
    comparisons=[]
    for m in MODES:
        for a,b in (("K4","K0"),("K4","K1"),("K4","K2"),("K4","K3"),("K3","K0")):
            left,right=a+":"+m,b+":"+m
            al,bl=pair[left],pair[right]
            assert [(r["request_id"],r["condition_id"]) for r in al]==[(r["request_id"],r["condition_id"]) for r in bl]
            g1,g2=metrics[left]["geom"],metrics[right]["geom"]
            gl,gr=geo[left],geo[right]
            grf=dict(delta=g1-g2 if g1 is not None and g2 is not None else None,
                     ci=[float(x) for x in np.nanquantile(gl-gr,[.025,.975])] if len(gl) and len(gr) else None)
            comps={f:paired(al,bl,f) for f in ("reasonable","unique","proxy_hit","violation","novel")}
            comps.update(illegal=paired(al,bl,"illegal_total","teacher_positions"),
                         JSD=paired(al,bl,"JSD_total","teacher_positions"),
                         proxy_mae=paired(al,bl,"proxy_error_sum","proxy_eval"),geometry=grf)
            comparisons.append(dict(a=a,b=b,mode=m,**comps))
    def get(a,b,m="C0"):
        return next(s for s in comparisons if s["a"]==a and s["b"]==b and s["mode"]==m)
    checks={}
    for k in ("K0","K3"):
        r=get("K4",k)
        checks[k]=dict(
            own_mass_ci=r["illegal"]["ci"][1]<0,
            violation_gain=r["violation"]["delta"]<=-PLAN["min_violation_drop"] and r["violation"]["ci"][1]<0)
    quality={}
    for k in ("K1","K2","K3"):
        r=get("K4",k)
        ma=metrics["K4:C0"]; mb=metrics[k+":C0"]
        quality[k]=dict(
            min_gain_CI=r["unique"]["delta"]>=PLAN["min_unique_gain"] and r["unique"]["ci"][0]>0,
            reasonable_gain=r["reasonable"]["delta"]>0,
            diversity=(ma["geom"] or 0)>=PLAN["diversity_ratio"]*(mb["geom"] or 1),
            mae=(ma["proxy_mae"] is not None and mb["proxy_mae"] is not None
                 and ma["proxy_mae"]-mb["proxy_mae"]<=PLAN["mae_increase_limit"]))
    mechanism=all(all(g.values()) for g in checks.values())
    strong=all(all(g.values()) for g in quality.values())
    cautious=all(g["diversity"] and g["mae"] for g in quality.values()) and all(
        get("K4",k)["unique"]["delta"]>0 for k in ("K2","K3"))
    decision=("PILOT_PASS" if strong else "CONDITIONAL_GO") if mechanism and (strong or cautious) else "STOP_AFTER_PILOT"
    result=dict(decision=decision,mechanism=checks,quality=quality,pilot_pass=mechanism and strong,
                matched_run_seed_count=1,requests_per_arm_mode=128,
                formal_seed_gate=mechanism and strong)
    dump(DATA/"generation_summary.json",metrics)
    dump(DATA/"matched_contrasts.json",comparisons)
    dump(DATA/"on_policy_prefix_bins.json",prefix_bins)
    dump(DATA/"decision.json",result)
    result_rows=[{k:v for k,v in p.items() if not isinstance(v,(dict,list))} for p in metrics.values()]
    csv_out(HERE/"reports/P37_experiment_summary.csv",result_rows)
    print(result,flush=True)


if __name__=="__main__":
    run()
