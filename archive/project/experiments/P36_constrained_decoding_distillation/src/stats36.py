"""Paired request analysis, structural uniqueness and prefix-level transfer diagnostics."""
from collections import Counter,defaultdict
from itertools import combinations
import time

import numpy as np

from common36 import HERE,RUN,DATA,PLAN,STOI,VOCAB,EOS,WINDOW,rng_seed,read,dump,csv_out
from labels36 import StructIndex,load_struct
from constraints import Grammar,State
from structures26 import composition_key
from mbr28 import fingerprint

ARMS=("K0","K1","K2","K3","K4")


def mean(items):
    return float(np.mean(items)) if len(items) else None


def replay(r,g):
    pref=State(g)
    seq=r["raw_generated_ids"]
    first=None
    invalid_reference=False
    invalid_eos=False
    diagnosed=0
    partial_eos=False
    for j,tok in enumerate(seq):
        w=VOCAB[tok]
        legal=pref.allowed(WINDOW-j,2)
        diagnosed+=1
        if w not in legal:
            first=j
            invalid_reference=pref.phase in ("atoms","edge","second") and w in g.indices and g.indices[w]>=pref.n
            invalid_eos=w=="<"
            partial_eos=invalid_eos and pref.phase in ("image","second")
            break
        if tok==EOS:
            break
        pref.append(w)
    return dict(illegal_first_pos=first,diagnosed_prefixes=diagnosed,invalid_reference_first=bool(invalid_reference),
                invalid_eos_first=bool(invalid_eos),pending_edge_eos=bool(partial_eos),unterminated_body=not seq or EOS not in seq)


class Geometry:
    def __init__(self):
        self.ref=StructIndex()
        self.g=Grammar(STOI)
        self.training_bank=defaultdict(list)
        admitted={x["sample_id"] for x in read(DATA/"teacher_candidate_manifest.json") if x["D1"]}
        self.train_slices=set()
        for row in read(RUN/"teacher"/"outcomes.json"):
            if row["sample_id"] in admitted:
                self.train_slices.add(row["slices"])
                if row["full_reconstruction"]:
                    s=load_struct(row)
                    self.training_bank[composition_key(s.composition)].append(s)

    def fit(self,s,t):
        return self.ref.match.fit(s,t) and self.ref.match.fit(t,s)

    def summarize(self,arm,endpoint,mode):
        begin=time.monotonic()
        root=RUN/"pilot"/arm/endpoint/mode
        roll=read(root/"outcomes.json")
        assert len(roll)==PLAN["eval_conditions"]*PLAN["samples_per_eval_condition"]
        details=[]
        pool=defaultdict(list)
        fp=[]
        hit_count=0
        maes=[]
        gs=[]
        for r in sorted(roll,key=lambda a:a["candidate_id"]):
            identity=dict(condition_id=r["condition_id"],candidate_id=r["candidate_id"],request_id=r["request_id"],
                          sample_id=r["sample_id"],reasonable=r["reasonable"],full=r["full_reconstruction"],
                          syntax=r["syntax_valid"],parsed=r["parse_ok"],native_graph=r["native_graph_ok"],
                          status=r["status"],unique=False,novel_unique=False,novel_to_both=False,
                          seed=PLAN["model_seed"],decoder=mode,endpoint=endpoint,arm=arm,
                          hit=False,error=None,**replay(r,self.g))
            if r["reasonable"]:
                s=load_struct(r)
                key=composition_key(s.composition)
                gs.append(set(r["elements"]))
                old=next((a for a,prior in pool[key] if self.fit(s,prior)),None)
                if old is None:
                    base,directional=self.ref.compare(s,"train")
                    novel=not (base or directional)
                    train_derived=r["slices"] in self.train_slices or any(self.fit(s,t) for t in self.training_bank[key])
                    identity.update(unique=True,novel_unique=novel,novel_to_both=not train_derived and novel,
                                    matched_train_group=base,ambiguous_match=directional)
                    pool[key].append((r["candidate_id"],s))
                    fp.append(fingerprint(s))
                else:
                    identity["duplicate_of"]=old
                if r.get("eform_proxy") is not None:
                    error=abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"])
                    maes.append(error)
                    identity["error"]=error
                    identity["hit"]=error<=PLAN["hit_abs_eV_atom"]
                    hit_count+=int(identity["hit"])
            details.append(identity)
        n=len(roll)
        reasonable=sum(r["reasonable"] for r in details)
        unique=sum(r["unique"] for r in details)
        geom=None
        if len(fp)>1:
            f,c,v=map(np.asarray,zip(*fp))
            lv=np.log(v)
            sim=np.clip(.75*(f@f.T)+.15*(c@c.T)+.10*np.exp(-abs(lv[:,None]-lv[None,:])),0,1)
            geom=float((1.-sim[np.triu_indices(len(fp),1)]).mean())
        jaccard=mean([1-len(x&y)/len(x|y) for x,y in combinations(gs,2)])
        gen=read(root/"generation.json")
        cpu=read(root/"cpu_timing.json")
        matching_s=time.monotonic()-begin
        totals=dict(arm=arm,endpoint=endpoint,decoder=mode,requests=n,
                    **{k:sum(r[k] for r in details) for k in ("syntax","parsed","native_graph","full","reasonable","unique","novel_unique","novel_to_both")},
                    geometric_distance=geom,composition_distance=jaccard,hit_n=hit_count,hit_request_rate=hit_count/n,
                    hit_reasonable_rate=hit_count/reasonable if reasonable else None,
                    hit_proxy_evaluable_rate=hit_count/len(maes) if maes else None,
                    mae=mean(maes),mae_denominator=len(maes),statuses=dict(Counter(r["status"] for r in details)),
                    eos=sum(r["first_eos"] is not None for r in roll),illegal_first=sum(r["illegal_first_pos"] is not None for r in details),
                    node_index_failure=sum(r["invalid_reference_first"] for r in details),eos_failure=sum(r["invalid_eos_first"] for r in details),
                    pending_edge_eos=sum(r["pending_edge_eos"] for r in details),
                    illegal_inspected_prefix_count=sum(r["diagnosed_prefixes"] for r in details),
                    generated_tokens=sum(r["generated_before_padding"] for r in roll),
                    generation_s=gen["wall_s"],cpu_pipeline_wall_s=cpu["wall_s"],cpu_service_s=cpu["cpu_s"],matching_s=matching_s,
                    score_forwards=sum(r["physical_forwards"] for r in gen["batches"]),
                    c2_mask_changes=sum(r["changed_top_choice"] for r in roll) if mode=="C2" else None,
                    c2_masked_steps=sum(r["masked_steps"] for r in roll) if mode=="C2" else None)
        totals.update(unique_per_gpu_min=60*unique/gen["wall_s"],
                      unique_per_pipeline_min=60*unique/(gen["wall_s"]+cpu["wall_s"]+matching_s))
        with (root/"request_metrics.json").open("w") as f:
            import json
            json.dump(details,f,ensure_ascii=False,indent=2,allow_nan=False)
        return totals,details


def bootstrap(left,right,keys,fields,kind):
    by_l,by_r=defaultdict(list),defaultdict(list)
    for rec in left:
        by_l[keys(rec)].append(rec)
    for rec in right:
        by_r[keys(rec)].append(rec)
    if sorted(by_l)!=sorted(by_r):
        raise ValueError(f"Unpaired bootstrap groups in {kind}")
    groups=sorted(by_l)
    rng=np.random.default_rng(rng_seed("paired",len(groups),kind))
    w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=PLAN["bootstrap_draws"])
    answer={}
    for field,denom in fields:
        def get(src):
            return np.array([sum(r[field] for r in src[g]) for g in groups])
        def size(src):
            return np.array([sum(r[denom] for r in src[g]) if denom else len(src[g]) for g in groups])
        n,m=get(by_l),get(by_r)
        ln,rn=size(by_l),size(by_r)
        if not len(groups) or not (ln.sum() and rn.sum()):
            raise ValueError("Empty bootstrap source")
        x=w@n/(w@ln)-w@m/(w@rn)
        answer[field]=dict(delta=float(n.sum()/ln.sum()-m.sum()/rn.sum()),
                           ci=[float(t) for t in np.quantile(x,[.025,.975])],
                           groups=len(groups),counts_left=int(ln.sum()),counts_right=int(rn.sum()))
    return answer


def diag_summary(arm,endpoint,kind):
    p=RUN/"pilot"/arm/endpoint/f"{kind}_prefix_diagnostic"
    group=read(p.with_suffix(".json"))
    t=sum(r["tokens"] for r in group)
    d=dict(tokens=t,sequences=len(group),groups=len({r["group"] for r in group}),
           illegal=sum(r["p_illegal"] for r in group)/t,kl=sum(r["kl"] for r in group)/t,
           kl_legal=sum(r["kl_c2"] for r in group)/t,nll=sum(r["nll"] for r in group)/t,
           wrong_top1=sum(r["illegal_argmax"] for r in group)/t,
           eos_nll=sum(r["eos_nll"] for r in group)/len(group),
           eos_wrong=sum(1-r["eos_correct"] for r in group)/len(group),
           eos_illegal_prob=sum(r["sum_illegal_eos"] for r in group)/sum(r["eos_den_neg"] for r in group),
           accuracy=sum(r["correct"] for r in group)/t)
    d["ppl"]=float(np.exp(d["nll"]))
    bins=defaultdict(list)
    for row in group:
        bins["<100" if row["tokens"]<100 else "100–199" if row["tokens"]<200 else "200+"].append(row)
    d["length_nll"]={k:sum(x["nll"] for x in v)/sum(x["tokens"] for x in v) for k,v in bins.items()}
    with np.load(p.with_suffix(".npz"),allow_pickle=False) as raw:
        d["by_phase"]={}
        for phase in sorted(set(raw["phase"])):
            relevant=raw["phase"]==phase
            d["by_phase"][phase]=dict(n=int(relevant.sum()),nll=float(raw["nll"][relevant].mean()),
                                       illegal=float(raw["illegal_prob"][relevant].mean()))
        m=raw["C2_support"]<len(VOCAB)
        d["constrained_nll"]=float(raw["nll"][m].mean())
        numeric=np.isin(raw["y"],[STOI[str(i)] for i in range(20)])
        focus={
            "U":numeric & np.isin(raw["phase"],["atoms","edge"]),
            "V":numeric & (raw["phase"]=="second"),
            "EOS":raw["y"]==EOS,
            "tau":raw["phase"]=="image",
            "masked": m,
            "teacher_raw_top_choice_blocked": np.take_along_axis(raw["teacher_prob"],
                raw["student_C0_prob"].argmax(-1)[:,None],axis=1).ravel()==0 if arm=="K0"
                else None
        }
        d["role_nll"]={k:dict(n=int(v.sum()),nll=float(raw["nll"][v].mean()),
                             illegal=float(raw["illegal_prob"][v].mean()))
                       for k,v in focus.items() if v is not None and v.any()}
    return d,group


def run():
    assert read(DATA/"teacher_distribution_receipt.json")["passed"]
    geom=Geometry()
    tables,details={},{}
    diagnosis,rec={},{}

    for arm in ARMS:
        for end in ("fixed","matched"):
            d=RUN/"pilot"/arm/end
            if not (d/"C0/outcomes.json").exists():
                continue
            for mode in ("C0","C2"):
                key=f"{arm}:{end}:{mode}"
                tables[key],details[key]=geom.summarize(arm,end,mode)
            for kind in ("real","teacher"):
                key=f"{arm}:{end}:{kind}"
                diagnosis[key],rec[key]=diag_summary(arm,end,kind)

    strides=[]
    def contrast(a,b,mode,endpoint="fixed",middle="fixed",mode_b=None):
        key=f"{a}:{endpoint}:{mode}"
        ref=f"{b}:{middle}:{mode_b or mode}"
        for r,s in zip(details[key],details[ref],strict=True):
            assert (r["condition_id"],r["candidate_id"])==(s["condition_id"],s["candidate_id"])
        checks=bootstrap(details[key],details[ref],lambda r:r["condition_id"],
                         [(m,None) for m in ("unique","reasonable","novel_unique","hit")],"generation")
        return dict(left=key,right=ref,**checks)

    for mode in ("C0","C2"):
        for a,b in (("K3","K0"),("K3","K1"),("K3","K2"),("K4","K0"),("K4","K1"),("K4","K2"),("K4","K3"),
                    ("K1","K0"),("K2","K0")):
            strides.append(contrast(a,b,mode))
    for a in ("K1","K2","K3","K4"):
        strides.append(contrast(a,"K0","C0",mode_b="C2"))

    eq=read(DATA/"equal_hours_receipt.json")
    if eq["passed"]:
        end={k:("fixed" if v["step"]==PLAN["updates"] else "matched") for k,v in eq["chosen"].items()}
        for mode in ("C0","C2"):
            for a,b in (("K3","K1"),("K3","K2"),("K4","K3")):
                strides.append(dict(contrast(a,b,mode,end[a],end[b]),equal_gpu=True))
    diags=[]
    for kind in ("real","teacher"):
        for a,b in (("K1","K0"),("K2","K0"),("K3","K0"),("K4","K0"),("K4","K3")):
            ka,kb=f"{a}:fixed:{kind}",f"{b}:fixed:{kind}"
            result=bootstrap(rec[ka],rec[kb],lambda r:r["group"],
                [("p_illegal","tokens"),("kl","tokens"),("kl_c2","tokens"),("nll","tokens"),("eos_nll",None)],
                kind)
            diags.append(dict(left=ka,right=kb,**result))
    get_stats=lambda a,mode="C0":tables[f"{a}:fixed:{mode}"]
    def go_contrast(a,b):
        rr=next(r for r in strides if r["left"]==f"{a}:fixed:C0" and r["right"]==f"{b}:fixed:C0")
        l,r=get_stats(a),get_stats(b)
        return dict(sufficient_unique=rr["unique"]["delta"]>=PLAN["min_unique_pp"] and rr["unique"]["ci"][0]>0,
                    reasonable_positive=rr["reasonable"]["delta"]>0,
                    diversity=l["geometric_distance"] is not None and r["geometric_distance"] is not None and
                    l["geometric_distance"]>=PLAN["diversity_min_ratio"]*r["geometric_distance"],
                    property_guard=l["mae"] is not None and r["mae"] is not None and
                    l["mae"]-r["mae"]<=PLAN["property_mae_tolerance"],
                    validation_nll=diagnosis[f"{a}:fixed:real"]["nll"]-diagnosis["K0:fixed:real"]["nll"]<=PLAN["val_nll_max_rise"])
    hard={b:go_contrast("K3",b) for b in ("K1","K2")}
    soft=go_contrast("K4","K3")
    soft["illegal_probability_reduced_both"]=all(
        next(r for r in diags if r["left"]==f"K4:fixed:{kind}" and r["right"]==f"K0:fixed:{kind}")["p_illegal"]["ci"][1]<0
        for kind in ("real","teacher"))
    a,b=get_stats("K4"),get_stats("K0","C2")
    dd=next(r for r in strides if r["left"]=="K4:fixed:C0" and r["right"]=="K0:fixed:C2")
    replace=dict(noninferiority=dd["unique"]["ci"][0]>-PLAN["direct_C2_noninferior_pp"],
                 diversity=a["geometric_distance"] is not None and b["geometric_distance"] is not None and
                 a["geometric_distance"]>=PLAN["diversity_min_ratio"]*b["geometric_distance"],
                 end_to_end_throughput=a["unique_per_pipeline_min"]>b["unique_per_pipeline_min"])
    hard_go=all(all(s.values()) for s in hard.values())
    soft_go=all(soft.values())
    result=dict(decision=("CONDITIONAL_GO_SINGLE_SEED" if soft_go or hard_go else "STOP_AFTER_PILOT"),
                P36_Hard_GO=hard_go,P36_Soft_GO=soft_go,hard_gates=hard,soft_gates=soft,
                can_replace_C2=all(replace.values()),replace_C2_gates=replace,
                joint_unlocked=hard_go and soft_go,adaptive_trained=False,formal_multiseed=False)
    dump(DATA/"generation_summary.json",tables)
    dump(DATA/"generation_contrasts.json",strides)
    dump(DATA/"prefix_summary.json",diagnosis)
    dump(DATA/"prefix_contrasts.json",diags)
    dump(DATA/"decision.json",result)
    metrics=[{k:v for k,v in t.items() if not isinstance(v,dict)} for t in tables.values()]
    csv_out(HERE/"reports/P36_experiment_summary.csv",metrics)
    print(result,flush=True)


if __name__=="__main__":
    run()
