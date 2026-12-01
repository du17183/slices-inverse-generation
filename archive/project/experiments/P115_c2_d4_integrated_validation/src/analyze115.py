"""Fixed-budget selection replay and paired, target-blocked C2 × D4 estimates."""
from math import ceil, sqrt
import sys
import time

import numpy as np
from scipy.stats import norm, t
from select111 import QUALITY, measure, take

from core115 import *

CELLS={"A":("C0","D2"),"B":("C0","D4"),"C":("C2","D2"),"D":("C2","D4")}
VECTORS={
    "C−A":{"C":1,"A":-1},"B−A":{"B":1,"A":-1},"D−C":{"D":1,"C":-1},"D−A":{"D":1,"A":-1},
    "C2 main":{"C":.5,"A":-.5,"D":.5,"B":-.5},"D4 main":{"B":.5,"A":-.5,"D":.5,"C":-.5},
    "Interaction":{"D":1,"C":-1,"B":-1,"A":1},
}
FIELDS=("parsed","native",*QUALITY,"unique_ratio","geometry","median_pairwise","nearest","geometry_clusters",
        "max_cluster_share","cluster_coverage","e3_coverage","unique_conditional_geometry","angle_geometry","relax",
        "eform_mae","gap_mae")
SUMMARY_FIELDS=(*FIELDS,"eligible_n","fallback","maxmin","quality_anchor")
RATES=set((*QUALITY,"parsed","native","unique_ratio","max_cluster_share","cluster_coverage","e3_coverage","relax"))

def finite_mean(seq):
    a=[x for x in seq if x is not None]
    return float(np.mean(a)) if a else None

def admitted(row):
    return bool(row["valid"] and row["fingerprint"] and row["score"] is not None and row["P0_error"]<=.35)

def pool_inputs(stage):
    old=P113/"data"/stage
    new=D/stage
    lock=read(M/"experiment_lock.json")
    expected=lock["panels"][stage]["requests"]
    refs=[q for q in read(old/"generated.json") if q["method"]=="MLE"]
    actual=read(new/"generated.json")
    check(new/"generated.json",read(new/"generation_receipt.json")["generated_sha256"])
    assert len(refs)==len(actual)==expected
    key_names=("prompt","prompt_sha256","candidate_id","tape_sha256","rng","request_id","condition","draw_index",
               "reconstruction_seed","target_id","target_system","composition","training_seed","reference_gap","atom_symbols")
    def index(records):
        return {q["request_id"]:q for q in records}
    b,a=index(refs),index(actual)
    assert len(a)==len(b)==expected and set(a)==set(b)
    for k in a:
        assert all(a[k][v]==b[k][v] for v in key_names),k
        assert a[k]["token_ids"][:len(a[k]["prompt"])]==a[k]["prompt"]
    cm={q["record_id"]:q for q in [*refs,*actual]}
    pools={"C0":read(new/"pools.json"),"C2":[q for q in read(old/"pools.json") if q["policy"]=="MLE"]}
    out={}
    for dec,pp in pools.items():
        assert len(pp)*8==expected
        for q in pp:
            s,z=q["seed"],q["target_id"]
            assert len(q["rows"])==8 and [p["draw"] for p in q["rows"]]==list(range(8))
            for r in q["rows"]:
                g=cm[r["id"]]
                assert (g["training_seed"],g["target_id"],g["draw_index"],g["composition"])==(s,z,r["draw"],r["composition"])
                assert (g["policy"]=="C0")== (dec=="C0")
                assert not r["parsed"] or r["cif"]
            out.setdefault((s,z),{})[dec]=q
    assert len(out)*8==expected and all(set(r)=={"C0","C2"} for r in out.values())
    keys=sorted(out)
    link=[]
    for s,z in keys:
        q=out[s,z]
        for j,(r0,r2) in enumerate(zip(q["C0"]["rows"],q["C2"]["rows"],strict=True)):
            g0,g2=cm[r0["id"]],cm[r2["id"]]
            assert g0["request_id"]==g2["request_id"]
            rr=dict(seed=s,target_id=z,draw=j,request_id=g0["request_id"],rng=g0["rng"],tape_sha256=g0["tape_sha256"])
            for dec,r,g in (("c0",r0,g0),("c2",r2,g2)):
                for f in ("id","valid","parsed","native","P0","P0_error","eform","gap","joint","cif","cif_sha","geom_sha","composition_match","terminal","geometry_status"):
                    rr[f"{dec}_{f}"]=r[f]
                rr[f"{dec}_logical_tokens"]=g["logical_tokens"]
            link.append(rr)
    return out,cm,link


def select(pools):
    raw,sel,log=[],[],[]
    times=Counter()
    for (seed,target),v in pools.items():
        for dec,q in v.items():
            rr=q["rows"]
            base=dict(seed=seed,target=target,composition=rr[0]["composition"],decode=dec,
                      eligible_n=sum(admitted(a) for a in rr),K=8,
                      n_comp_changed=sum(a["composition_match"] is False for a in rr),
                      finite_evaluator_triple=sum(a["valid"] and all(a[k] is not None for k in ("P0","eform","gap")) for a in rr))
            raw.append(base|measure(q,list(range(8)),8))
            for cell,(dc,policy) in CELLS.items():
                if dc!=dec:
                    continue
                t0=time.perf_counter()
                indices,why=take(rr,q["distance"],policy,3,seed,target)
                seconds=time.perf_counter()-t0
                times[cell]+=seconds
                tally=Counter(x["reason"] for x in why)
                assert len(indices)==len(set(indices))==3
                assert len(why)==3
                sel.append(base|dict(cell=cell,selector=policy,R=3,fallback=tally["quality-fallback"],maxmin=tally["MaxMin"],
                     quality_anchor=tally["quality-start"],seconds=seconds)|measure(q,indices,8))
                by={n["candidate"]:n for n in why}
                for i,row in enumerate(rr):
                    chosen=by.get(i)
                    why0=chosen["reason"] if chosen else ("below_eligibility" if policy=="D4" and not admitted(row) else "not_selected")
                    log.append(dict(seed=seed,target=target,cell=cell,draw=i,id=row["id"],eligible=admitted(row),
                        valid=row["valid"],P0_error=row["P0_error"],score=row["score"],selected=chosen is not None,
                        rank=indices.index(i)+1 if chosen is not None else None,reason=why0,
                        selection_score=chosen["selection_score"] if chosen is not None else None))
    return raw,sel,log,dict(times)


def entry_array(data,field,terms,targets,seeds):
    used=list(terms)
    x=np.array([[[data[s,z][a][field] for a in used] for z in targets] for s in seeds],dtype=float)
    w=np.array([terms[k] for k in used])
    neg=np.maximum(-w,0.)
    pos=np.maximum(w,0.)
    ok=np.isfinite(x).all(2)
    old=np.nan_to_num(x)@neg
    new=np.nan_to_num(x)@pos
    return np.where(ok,old,np.nan),np.where(ok,new,np.nan)


def block_estimate(a,b,boots,signs):
    valid=np.isfinite(a)&np.isfinite(b)
    d=np.where(valid,b-a,np.nan)
    use=valid.sum(0)
    good=use>0
    if not good.any():
        return dict(n=0)
    col=np.divide(np.nansum(d,axis=0),use,out=np.zeros(len(use)),where=good)
    old=np.divide(np.nansum(np.where(valid,a,np.nan),axis=0),use,out=np.zeros(len(use)),where=good)
    denom=EMAIL_REDACTED(float)
    ce=np.divide(boots@col,denom,out=np.full(len(denom),np.nan),where=denom>0)
    bd=np.divide(boots@old,denom,out=np.full(len(denom),np.nan),where=denom>0)
    re=np.divide(ce,bd,out=np.full(len(denom),np.nan),where=bd>0)
    paired=col[good]
    avg=paired.mean()
    base=old[good].mean()
    perm=signs[:,good]@paired/len(paired)
    sd=float(np.std(paired,ddof=1)) if len(paired)>1 else None
    ds=[float(np.nanmean(r)) if np.isfinite(r).any() else None for r in d]
    sc=None
    ss=None
    if len(ds)>1 and all(x is not None for x in ds):
        ss=float(np.std(ds,ddof=1))
        delta=float(t.ppf(.975,len(ds)-1)*ss/sqrt(len(ds)))
        sc=[float(np.mean(ds)-delta),float(np.mean(ds)+delta)]
    return dict(n=int(good.sum()),seed_target_pairs=int(valid.sum()),base=float(base),delta=float(avg),
                relative=float(avg/base) if base>0 else None,
                relative_ci=np.nanquantile(re,[.025,.975]).tolist() if np.isfinite(re).any() else None,
                ci95=np.nanquantile(ce,[.025,.975]).tolist(),simultaneous_lcb_8=float(np.nanquantile(ce,.05/8)),
                p=(1+int(np.count_nonzero(np.abs(perm)>=abs(avg)-1e-14)))/(1+len(signs)),
                by_seed=ds,seed_sd=ss,seed_ci95=sc,paired_target_sd=sd)


def annotate_holm(rows_):
    ordered=sorted((r for r in rows_ if r["n"]),key=lambda r:r["p"])
    previous=0.
    for i,r in enumerate(ordered):
        previous=min(1.,max(previous,(len(ordered)-i)*r["p"]))
        r["holm_p"]=previous


def mean_rows(data,kind):
    columns=SUMMARY_FIELDS if kind=="cell" else (*FIELDS,"eligible_n")
    summaries=[]
    for label in sorted({o[kind] if kind=="cell" else o["decode"] for o in data}):
        group=[o for o in data if o.get(kind if kind=="cell" else "decode")==label]
        slots=sum(o.get("R",8) for o in group)
        ncomp={o["composition"] for o in group}
        count={k:round(sum(o[k]*o.get("R",8) for o in group)) for k in ("parsed","native",*QUALITY)}
        summaries.append(dict(label=label,pools=len(group),slots=slots,target_compositions=len(ncomp),
              valid_represented_compositions=len({o["composition"] for o in group if o["valid"]>0}),
              counts=count,**{k:finite_mean([o[k] for o in group]) for k in columns}))
    return summaries


def gate(stage, outcomes, covariance):
    assert stage in ("pilot","test")
    if stage=="pilot":
        old=read(P113/"data/pilot/generation_receipt.json")
        lease=read(M/"pilot_lease.json")
        c0=[x for x in outcomes if x["decode"]=="C0"]
        valid_n=round(sum(x["valid"]*8 for x in c0))
        coverage=sum(x["finite_evaluator_triple"] for x in c0)/valid_n if valid_n else None
        estimate=lease["seconds"]/256*2496*1.35
        success=(len(c0)==32 and (coverage is None or coverage>=.90) and
                 estimate+lease["seconds"]<=900 and lease["device_released"] and old["status"]=="PASS")
        design={}
        for name,dr,x0 in (("raw_C2_valid",("pool","C2−C0","valid"),.05),
                            ("C2_D4_geometry",("selected","D−C","geometry"),.0052),
                            ("C0_D4_geometry",("selected","B−A","geometry"),.0052)):
            sd=covariance[dr]["paired_target_sd"]
            z=(norm.ppf(.975)+norm.ppf(.8))
            detect=x0*sqrt(104)/sd if sd else None
            design[name]=dict(sd=sd,design_effect=x0,required_n_80=ceil((z*sd/x0)**2) if sd else None,
                           approx_power_104=float(norm.sf(1.96-detect)+norm.cdf(-1.96-detect)) if detect else None,
                           mde80_104=float(z*sd/sqrt(104)) if sd else None)
        save(M/"pilot_gate.json",dict(status="PASS" if success else "STOP",paired_targets=len(c0),
              valid_c0=valid_n,prediction_coverage=coverage,pilot_GPU_s=lease["seconds"],
              planned_formal_targets=104,projected_total_gpu_s=estimate+lease["seconds"],power=design,
              outcome_direction_used=False))
        return success
    return True


def main(stage):
    assert stage in ("pilot","test")
    pp,_,links=pool_inputs(stage)
    raw,selected,logs,times=select(pp)
    root=D/stage
    assert len(raw)*2==len(selected) and len(logs)==len(selected)*8
    emit(root/"paired_candidate_index.csv",links)
    emit(root/"selection_ledger.csv",logs)
    emit(root/"pools_by_target_seed.csv",raw)
    emit(root/"selected_by_target_seed.csv",selected)
    save(root/"selection_rows.json",selected)
    save(root/"selector_time.json",times)
    summary=mean_rows(raw,"pool")+mean_rows(selected,"cell")
    save(root/"summary.json",summary)
    emit(root/"summary.csv",summary)
    rng=np.random.default_rng(1152026)
    targets=sorted({z for s,z in pp})
    seeds=sorted({s for s,z in pp})
    n=len(targets)
    boots=rng.multinomial(n,np.repeat(1/n,n),size=20000).astype(float)
    signs=(2*rng.integers(0,2,size=(20000,n))-1).astype(float)
    val=defaultdict(dict)
    for r in raw:
        val[r["seed"],r["target"]][r["decode"]]=r
    selected_map=defaultdict(dict)
    for r in selected:
        selected_map[r["seed"],r["target"]][r["cell"]]=r
    tests=[]
    for layer,data,terms,fields in (
        ("pool",val,{"C2−C0":{"C2":1,"C0":-1}},(*FIELDS,"eligible_n")),
        ("selected",selected_map,VECTORS,FIELDS)):
        for name,w in terms.items():
            for f in fields:
                r=block_estimate(*entry_array(data,f,w,targets,seeds),boots,signs)
                tests.append(dict(layer=layer,contrast=name,metric=f,seed_ids=seeds,**r))
    annotate_holm([x for x in tests if x["contrast"] in ("B−A","D−C") and x["metric"]=="geometry"])
    annotate_holm([x for x in tests if x["contrast"]=="Interaction" and x["metric"] in ("valid","unique_ratio","geometry")])
    emit(root/"effects.csv",tests)
    save(root/"effects.json",tests)
    combos={(x["layer"],x["contrast"],x["metric"]):x for x in tests}
    comp=[]
    for dec in ("C0","C2"):
        items=[r for r in raw if r["decode"]==dec]
        comp.append(dict(decode=dec,target_compositions=n,valid_compositions=len({r["composition"] for r in items if r["valid"]>0}),
                     composition_changes=sum(r["n_comp_changed"] for r in items),possible_forced_prompt_compositions=n))
    save(root/"composition_audit.json",comp)
    result=gate(stage,raw,combos)
    print(stage,"paired",n,len(seeds),"candidates",len(links)*2,"selector cells",len(selected),"gate",result,flush=True)
    return result


if __name__=="__main__":
    raise SystemExit(not main(sys.argv[1]))
