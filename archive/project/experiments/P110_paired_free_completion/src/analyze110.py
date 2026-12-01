"""Blind-compatible paired endpoint statistics, with an explicit structure-level sampling unit."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import os
import sys
import time
import numpy as np
from scipy.stats import binomtest,norm
from io110 import *

METRICS=("valid","parsed","native","relax","eform_hit","gap_ref_hit","joint_ref_hit","additional_tokens","eform_error","gap_error")
BINARY=set(METRICS[:7])

def boot(a,b,strata):
    pa=np.array([np.nan if x is None else x for x in a],dtype=float)
    pb=np.array([np.nan if x is None else x for x in b],dtype=float)
    ok=np.isfinite(pa)&np.isfinite(pb)
    if not ok.any():
        return dict(n=0,mean_a=None,mean_b=None,delta=None,relative=None,ci95=None)
    delta=(pb-pa)[ok]
    s=np.asarray(strata)[ok]
    n=len(delta)
    rng=np.random.default_rng(1102026)
    rep=np.zeros(10000)
    for group in sorted(set(s)):
        v=delta[s==group]
        rep+=v[rng.integers(len(v),size=(10000,len(v)))].sum(1)/n
    x,y=float(pa[ok].mean()),float(pb[ok].mean())
    return dict(n=n,mean_a=x,mean_b=y,delta=float(delta.mean()),relative=(y-x)/x if x else None,
                ci95=np.quantile(rep,[.025,.975]).tolist())

def length_difference(x,y):
    if x==y:return 0
    s=list(range(len(x)+1))
    for ii,q in enumerate(y,1):
        t=[ii]
        for p,r in enumerate(x):
            t.append(min(t[-1]+1,s[p+1]+1,s[p]+(r!=q)))
        s=t
    return s[-1]

def metadata(name,r):
    geo=r["geometry"]
    prop=r["property"] or {}
    e=prop.get("eform")
    g=prop.get("gap")
    eform_err=abs(e-r["condition"][0]["formation_energy_per_atom"]) if e is not None else None
    gap_err=abs(g-r["reference_gap"]) if g is not None and r["reference_gap"] is not None else None
    valid=geo["valid"]
    return dict(row_id=r["row_id"],scope=name,group_id=r["group_id"],structure_id=r["structure_id"],view=r["view"],
        split=r["split"],position=r["position"],phase=r["phase"],reference_next_type=r["reference_next_type"],decode=r["decode"],
        seed="greedy" if r["sampling_seed"] is None else str(r["sampling_seed"]),terminal=r["terminal"],status=geo["status"],
        eform=e,gap=g,eform_error=eform_err,gap_error=gap_err,eform_hit=valid and eform_err is not None and eform_err<=.35,
        gap_ref_hit=valid and gap_err is not None and gap_err<=.50,
        joint_ref_hit=valid and eform_err is not None and eform_err<=.35 and gap_err is not None and gap_err<=.50,
        valid=valid,parsed=geo["parsed"],native=geo["native_valid"] is True,relax=geo["relax_converged"] is True,
        relaxed_ran=geo["relax_ran"] is True,additional_tokens=len(r["suffix"]),first_eos=r["first_eos"],cif=geo["cif"],
        structure_sha=geo["structure_sha256"],cif_sha=geo["cif_sha256"])

def summary(panels):
    output=[]
    for (scope,decode,seed,stratum),rs in sorted(panels.items()):
        for k in METRICS:
            r=boot([x["A"][k] for x in rs],[x["B"][k] for x in rs],[x["A"]["split"] for x in rs])
            if k in BINARY and seed!="sampling_pooled":
                a,b,c,d=(sum(int(x["A"][k])==v and int(x["B"][k])==w for x in rs)
                         for v,w in ((0,0),(1,0),(0,1),(1,1)))
                p=float(binomtest(b,b+c).pvalue) if b+c else 1.
                r.update(neither=a,only_a=b,only_b=c,both=d,mcnemar_p=p)
                r["discordance"]=(b+c)/len(rs)
            output.append(dict(stage=scope,decode=decode,seed=seed,stratum=stratum,outcome=k,**r))
    return output

def main(scope):
    import graph65
    from geometry38 import profile,metric
    from pymatgen.core import Structure
    from reference65 import matcher,pair
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    root=D/scope
    t=time.monotonic()
    eos=read(read(M/"plan.json")["source_vocabulary"])["<"]
    data=read(root/"property_records.json")
    models={x["row_id"]:x for x in data}
    dis={r["row_id"]:metadata(scope,r) for r in data}
    m=matcher()
    @lru_cache(maxsize=None)
    def structure(path):return Structure.from_dict(read(path))
    @lru_cache(maxsize=None)
    def fingerprint(path):return profile(structure(path))
    @lru_cache(maxsize=3000)
    def gparse(text):return graph65.graph(text)
    @lru_cache(maxsize=None)
    def structmatch(a,b):
        if a==b:return True,False
        return pair(m,structure(a),structure(b))
    aligned=defaultdict(dict)
    families=defaultdict(list)
    for o in dis.values():
        aligned[o["decode"],o["seed"],o["group_id"]][o["view"]]=o
        families[o["decode"],o["seed"],o["view"]].append(o)
    observations=[]
    panels=defaultdict(list)
    errors=[]
    def cmp(a,b):
        return structmatch(*sorted((a,b)))
    for (dec,ss,gid),v in sorted(aligned.items()):
        assert set(v)=={"A","B"}
        x,y=v["A"],v["B"]
        o,p=models[x["row_id"]],models[y["row_id"]]
        suffix_o,suffix_p=o["suffix"],p["suffix"]
        item=dict(scope=scope,decode=dec,seed=ss,group_id=gid,structure_id=x["structure_id"],split=x["split"],position=x["position"],
            reference_next_type=x["reference_next_type"],same_suffix=suffix_o==suffix_p,
            first_divergence=next((j for j,(a,b) in enumerate(zip(suffix_o,suffix_p)) if a!=b),
                                  min(len(suffix_o),len(suffix_p)) if len(suffix_o)!=len(suffix_p) else None),
            edit_distance=length_difference(suffix_o,suffix_p),suffix_length_delta=len(suffix_p)-len(suffix_o),
            same_stop=o["terminal"]==p["terminal"],terminal_A=o["terminal"],terminal_B=p["terminal"],
            first_A=suffix_o[0] if suffix_o else None,first_B=suffix_p[0] if suffix_p else None,
            two_valid=x["valid"] and y["valid"],E3=None,E2=None,structure_fp_distance=None,angle_distance=None,
            first_token_eos_A=bool(suffix_o and suffix_o[0]==eos), first_token_eos_B=bool(suffix_p and suffix_p[0]==eos))
        for key in ("status","valid","eform","gap","eform_error","gap_error","eform_hit","joint_ref_hit","cif_sha"):
            item[key+"_A"]=x[key]
            item[key+"_B"]=y[key]
        if item["two_valid"]:
            po,pp=(q["geometry"]["structure_json"] for q in (o,p))
            try:
                match,asymmetric=cmp(po,pp)
                item["E3"]=bool(match)
                item["E3_one_direction"]=bool(asymmetric)
            except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError) as ex:
                errors.append(dict(scope=scope,group_id=gid,test="E3",error=repr(ex)))
            try:
                gs=gparse(o["slices"])
                gt=gparse(p["slices"])
                item["E2"]=graph65.equivalent(gs,gt).verdict
            except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError,KeyError) as ex:
                errors.append(dict(scope=scope,group_id=gid,test="E2",error=repr(ex)))
            try:
                ds,ang=metric([fingerprint(po)],[fingerprint(pp)])
                item["structure_fp_distance"]=float(ds[0,0])
                item["angle_distance"]=float(ang[0,0]) if np.isfinite(ang[0,0]) else None
            except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError) as ex:
                errors.append(dict(scope=scope,group_id=gid,test="fingerprint",error=repr(ex)))
        observations.append(item)
        for bucket in ("all",x["reference_next_type"]):
            panels[scope,dec,ss,bucket].append(v)
        pos=x["position"]
        bin_name="0-63" if pos<64 else "64-127" if pos<128 else "128-255" if pos<256 else "256-414"
        panels[scope,dec,ss,bin_name].append(v)
    seeds=sorted({q["seed"] for q in dis.values() if q["seed"]!="greedy"})
    for dec in ("C0","C2"):
        for bucket in {v[3] for v in panels if v[1]==dec}:
            each=[{r["A"]["group_id"]:r for r in panels[scope,dec,s,bucket]} for s in seeds]
            src=set(each[0])
            if not src:continue
            assert all(set(q)==src for q in each)
            for gid in sorted(src):
                g=[u[gid] for u in each]
                joint={}
                for v in ("A","B"):
                    v0=g[0][v].copy()
                    for k in METRICS:
                        x=[q[v][k] for q in g if q["A"][k] is not None and q["B"][k] is not None]
                        v0[k]=float(np.mean(x)) if x else None
                    joint[v]=v0
                panels[scope,dec,"sampling_pooled",bucket].append(joint)
    metrics=summary(panels)
    primary=[x for x in metrics if x["decode"]=="C2" and x["seed"]=="greedy" and x["stratum"]=="all" and x["outcome"] in ("valid","eform_hit")]
    if scope=="test":
        adj=0.
        for i,x in enumerate(sorted(primary,key=lambda r:r["mcnemar_p"])):
            adj=max(adj,min(1.,(2-i)*x["mcnemar_p"]))
            x["holm"]=adj
            x["observed_mde_80"]=(norm.ppf(.9875)+norm.ppf(.8))*np.sqrt(x["discordance"]/x["n"])
    div=[]
    for (dec,ss,v),rs in sorted(families.items()):
        unique=defaultdict(list)
        e2=defaultdict(list)
        all_profiles=[]
        for x in sorted(rs,key=lambda r:r["group_id"]):
            if not x["valid"]:continue
            stpath=models[x["row_id"]]["geometry"]["structure_json"]
            st=structure(stpath)
            f=st.composition.reduced_formula
            dup=False
            for z in unique[f]:
                try:
                    dup=cmp(z,stpath)[0]
                except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError) as ex:
                    errors.append(dict(scope=scope,group_id=x["group_id"],test="diversity_E3",error=repr(ex)))
                if dup:break
            if not dup:unique[f].append(stpath)
            text=models[x["row_id"]]["slices"]
            try:
                ga=gparse(text)
                if not any(graph65.equivalent(ga,z).verdict=="EQUAL" for z in e2[ga.bucket]):e2[ga.bucket].append(ga)
            except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError,KeyError) as ex:
                errors.append(dict(scope=scope,group_id=x["group_id"],test="diversity_E2",error=repr(ex)))
            try:
                all_profiles.append(fingerprint(stpath))
            except (ValueError,TypeError,RuntimeError,IndexError,ArithmeticError) as ex:
                errors.append(dict(scope=scope,group_id=x["group_id"],test="diversity_fp",error=repr(ex)))
        mean=None
        if len(all_profiles)>1:
            basis,_=metric(all_profiles)
            mean=float(basis[np.triu_indices(len(basis),1)].mean())
        div.append(dict(scope=scope,decode=dec,seed=ss,view=v,requests=len(rs),valid=sum(x["valid"] for x in rs),
          E3_unique=sum(map(len,unique.values())),E2_clusters=sum(map(len,e2.values())),fingerprint_n=len(all_profiles),
          mean_structure_pairwise_distance=mean,compositions=len(unique),status_counts=Counter(r["status"] for r in rs)))
    emit(root/"per_arm_rows.csv",dis.values())
    emit(root/"paired_results.csv",observations)
    emit(root/"statistics.csv",metrics)
    emit(root/"diversity.csv",div)
    if errors:emit(root/"analysis_errors.csv",errors)
    conf=read(M/"plan.json")["pairs"][scope]["n"]
    assert len(primary)==2 and all(x["n"]==conf for x in primary)
    def describe(r):
        actual=[x for x in r if x["two_valid"]]
        ds=[x["structure_fp_distance"] for x in actual if x["structure_fp_distance"] is not None]
        es=[x["angle_distance"] for x in actual if x["angle_distance"] is not None]
        def paired_number(field,validity=None):
            y=[x for x in r if validity is None or validity(x)]
            return boot([0.]*len(y),[field(x) for x in y],[x["split"] for x in y])
        delta=Counter(x["edit_distance"] for x in r)
        return dict(n=len(r),different_suffix=sum(not x["same_suffix"] for x in r),
                    different_first=sum(x["first_A"]!=x["first_B"] for x in r),both_valid=len(actual),
                    E2_known=sum(q["E2"] in ("EQUAL","DIFFERENT") for q in actual),
                    E2_equal=sum(q["E2"]=="EQUAL" for q in actual),
                    E3_known=sum(q["E3"] is not None for q in actual),E3_equal=sum(q["E3"] is True for q in actual),
                    E3_equal_structure_CI=paired_number(lambda x:float(x["E3"]),lambda x:x["two_valid"] and x["E3"] is not None),
                    rdf_or_combined_fingerprint_mean=float(np.mean(ds)) if ds else None,
                    angle_mean=float(np.mean(es)) if es else None,eos_at_first_A=sum(x["first_token_eos_A"] for x in r),
                    eos_at_first_B=sum(x["first_token_eos_B"] for x in r),median_edit=float(np.median([x["edit_distance"] for x in r])),
                    edit_counts=delta)
    extra=[]
    for dec in ("C0","C2"):
        for seed in ("greedy",*seeds):
            r=[x for x in observations if x["decode"]==dec and x["seed"]==seed]
            extra.append(dict(decode=dec,seed=seed,**describe(r)))
    save(root/"final_analysis.json",dict(scope=scope,primary=primary,comparison=extra,diversity=div,
         seconds=time.monotonic()-t,n=conf,analysis_errors=len(errors),rng=1102026,bootstrap=10000))
    print(scope,primary,"time",time.monotonic()-t,flush=True)

if __name__=="__main__":main(sys.argv[1])
