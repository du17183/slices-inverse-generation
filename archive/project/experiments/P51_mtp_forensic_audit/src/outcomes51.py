"""Replay frozen endpoint readout, equivalence edges and group-paired statistics."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np
import spglib

from common51 import DATA, EXP, P50, REPORT, ROOT, SEEN, dump, load, table
from study50 import key, weight
from io27 import EOS
from clock51 import ARMS


def safe(n,d):
    return np.divide(n,d,out=np.full(np.broadcast(n,d).shape,np.nan),where=d!=0)


def interval(values):
    arr=np.asarray(values)
    valid=arr[np.isfinite(arr)]
    return np.quantile(valid,[.025,.975]).tolist() if len(valid) else None


def effect(left,right,boot_left,boot_right,unique=False):
    delta=float(left-right)
    dif=boot_left-boot_right
    p50=delta-(dif-np.nanmean(dif)) if unique else dif
    return dict(delta=delta,ci=interval(p50),raw_reselection_ci=interval(dif))


def greedy(bits, neighbors, novel):
    n=out=0
    while bits:
        one=bits&-bits
        n+=1
        out+=bool(novel&one)
        bits &= ~neighbors[one]
    return n,out


def rededup(rows,matches,groups,draws):
    masks=[0]*draws.shape[1]
    eligible={r["candidate_id"] for r in rows if r["eligible"]}
    assert eligible==set(matches["eligible"])
    all_bits=novel=0
    neighbors={}
    for i in eligible:
        one=1<<i
        neighbors[one]=one
        masks[groups[i]]|=one
        all_bits|=one
        if not rows[i]["training_match"]:
            novel|=one
    novel_ids={i for i in eligible if not rows[i]["training_match"]}
    assert novel_ids==set(matches["reference_absent_or_new"])
    for i,j in matches["pairs"]:
        neighbors[1<<i]|=1<<j
        neighbors[1<<j]|=1<<i
    vals=greedy(all_bits,neighbors,novel)
    assert vals==(sum(r["unique"] for r in rows),sum(r["novel_unique"] for r in rows))
    distributions=[]
    for selected in draws:
        subset=0
        for g in np.flatnonzero(selected):
            subset |= masks[g]
        distributions.append(greedy(subset,neighbors,novel))
    return vals,np.asarray(distributions)/len(rows)


def species_and_system(structure):
    lattice=np.asarray(structure["lattice"]["matrix"])
    elems=[site["species"][0]["element"] for site in structure["sites"]]
    assert all(len(site["species"])==1 and abs(site["species"][0]["occu"]-1)<1e-6
               for site in structure["sites"])
    atom_types=[sorted(set(elems)).index(e)+1 for e in elems]
    positions=np.asarray([site["abc"] for site in structure["sites"]])
    try:
        res=spglib.get_symmetry_dataset((lattice,positions,atom_types),symprec=.1,angle_tolerance=5.)
        number=res.number if res is not None else 0
    except (TypeError,ValueError,RuntimeError):
        number=0
    system="unknown"
    if number:
        system=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")[
            int(np.searchsorted([2,15,74,142,167,194,230],number))]
    return elems,system


def geometry(path,matches,group,draws):
    SEEN.add(path/"distances.npz")
    with np.load(path/"distances.npz",allow_pickle=False) as f:
        reps=np.asarray(matches["representatives"],dtype=int)
        by_group=np.eye(draws.shape[1])[group[reps]]
        answer={}
        for k,name in (("p30","geometry"),("angular","angular")):
            values=f[k]
            assert values.shape==(len(reps),len(reps))
            ok=np.isfinite(values)&~np.eye(len(reps),dtype=bool)
            a=by_group.T @ np.where(ok,values,0) @ by_group
            b=by_group.T @ ok.astype(float) @ by_group
            answer[name]=(float(values[ok].mean()),safe(((draws@a)*draws).sum(1),((draws@b)*draws).sum(1)))
    return answer


def per_group(x,den,groups,draws):
    a=np.bincount(groups,weights=np.where(den,x,0),minlength=draws.shape[1])
    b=np.bincount(groups,weights=den,minlength=draws.shape[1])
    return float(a.sum()/b.sum()) if b.sum() else None,safe(draws@a,draws@b)


def audit_cells(clocks):
    saved=load(P50/"data/requests.json")
    assert len(saved)==500
    gnames=sorted({r["crystal_group"] for r in saved})
    group=np.asarray([gnames.index(r["crystal_group"]) for r in saved])
    assert len(gnames)==50 and (np.bincount(group)==10).all()
    draws=np.random.default_rng(key("generation_group_bootstrap")).multinomial(
        len(gnames),[1/len(gnames)]*len(gnames),size=10000)
    plan=load(P50/"config/plan.json")
    legacy={}
    for stage in ("TOP","MuToR","LightMTP"):
        r=load(P50/"data"/f"{stage}_generation_results.json")
        for cell in r["cells"]:
            p=cell["arm"],cell["decode"]
            if p in legacy:
                assert cell==legacy[p]
            legacy[p]=cell
    ref=load(ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json")
    validation={}
    groups=None
    result=[]
    allrows={}
    boots={}
    sys_unknown=0
    formula_checks=[]
    val_counts={}
    with gzip.open(DATA/"P50_request_rows_verified.jsonl.gz","wt",encoding="utf-8") as f:
        for arm in ARMS:
            m=load(P50/"data"/f"validation_{arm}.json")
            vv={r["group"]:r["H1"]["metrics"] for r in m}
            assert len(vv)==len(m)==238
            if groups is None:
                groups=list(vv)
            else:
                assert list(vv)==groups
            val_counts[arm]={k:[(q[k][0],q[k][1]) for q in vv.values()] for k in ("all","long_sequence")}
            validation[arm]={k:sum(y for _,y in v)/sum(x for x,_ in v) for k,v in val_counts[arm].items()}
            for dec in ("C0","C2"):
                path=P50/"runs/pilot"/arm/dec
                raw=load(path/"raw.json")
                records=load(path/"outcomes.json")
                matching=load(path/"matching.json")
                decoding=load(path/"decode_timing.json")
                cpu=load(path/"cpu_timing.json")
                assert decoding["model_step"]==clocks[arm]["row"]["step"]
                assert not decoding["future_heads_called"] and len(raw)==500
                assert decoding["weight_sha"]==clocks[arm]["row"]["sha256"]
                items=[]
                for i,(orig,row,src) in enumerate(zip(raw,records,saved,strict=True)):
                    assert orig["candidate_id"]==row["candidate_id"]==src["candidate_id"]==i
                    assert row["request_id"]==orig["request_id"]==src["request_id"]
                    assert row["rng_seed"]==orig["rng_seed"]==src["rng"]
                    assert row["crystal_group"]==src["crystal_group"]
                    assert row["condition"]==orig["condition"]==src["condition"]
                    assert row["target_system"]==src["target_system"]
                    ids=row["token_ids"]
                    assert len(ids)==415 and ids==orig["token_ids"]
                    # P28 packaging records EOS position in the full sequence
                    # including BOS. P30 consumes the exact same first-prefix index.
                    first=ids.index(EOS) if EOS in ids else None
                    assert first==row["first_eos"],(arm,dec,i,first,row["first_eos"])
                    assert row["weight_sha"]==orig["weight_sha"]==decoding["weight_sha"]
                    record={**row,"model_arm":arm,"decode":dec}
                    if row.get("structure_json"):
                        sr=load(Path(row["evidence_dir"])/row["structure_json"])
                        atoms,system=species_and_system(sr)
                        sys_unknown+=int(system=="unknown")
                        record.update(n_atoms=len(atoms),observed_crystal_system=system)
                        if row.get("eform_proxy") is not None:
                            expected=row["energy_per_atom_eV"]-sum(ref[e] for e in atoms)/len(atoms)
                            err=abs(expected-row["eform_proxy"])
                            assert err<1e-8,(arm,dec,i,expected,row["eform_proxy"])
                            formula_checks.append(err)
                    f.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
                    items.append(record)
                allrows[arm,dec]=items
                (unique,novel),resampling=rededup(items,matching,group,draws)
                n=len(items)
                eligible=np.array([r["eligible"] for r in items])
                proxy=np.array([r.get("eform_proxy") if r.get("eform_proxy") is not None else np.nan for r in items])
                measured=eligible&np.isfinite(proxy)
                err=np.abs(proxy-plan["target"])
                hit=measured&(err<=plan["proxy_window"])
                geom=geometry(path,matching,group,draws)
                metrics={"unique":(unique/n,resampling[:,0]),"novel":(novel/n,resampling[:,1]),
                   "proxy_mae":per_group(err,measured,group,draws),
                   "hit_all":per_group(hit,np.ones(n,dtype=bool),group,draws),
                   "hit_eligible":per_group(hit,eligible,group,draws),
                   "coverage":per_group(measured,eligible,group,draws),**geom}
                k50=legacy[arm,dec]
                assert [unique,novel,measured.sum(),eligible.sum()]==[k50["unique"],k50["novel"],k50["proxy_n"],k50["reasonable_count"]]
                for k,kold in (("proxy_mae","proxy_mae"),("geometry","geometry"),("hit_all","proxy_hit_all")):
                    assert abs(metrics[k][0]-k50[f"rate_{kold}"])<1e-7
                boots[arm,dec]=metrics
                e2e=decoding["seconds"]+cpu["seconds"]+matching["matching_wall_s"]
                cr=clocks[arm]["row"]
                result.append(dict(arm=arm,decode=dec,train_seed=42,requests=n,status_failures=n-int(eligible.sum()),
                    eligible=int(eligible.sum()),reasonable_unique=unique,novel_unique=novel,unique_rate=unique/n,
                    novel_rate=novel/n,train_match_all=sum(r["training_match"] for r in items),
                    train_match_eligible=sum(r["training_match"] and r["eligible"] for r in items),
                    train_match_unique=unique-novel,heldout_match_all=sum(r["test_match"] for r in items),
                    geometry=geom["geometry"][0],angular=geom["angular"][0],
                    proxy_n=int(measured.sum()),proxy_coverage=metrics["coverage"][0],
                    proxy_mae=metrics["proxy_mae"][0],proxy_mean_signed_error=float(np.mean(proxy[measured]-plan["target"])),
                    proxy_hit_count=int(hit.sum()),proxy_hit_all=float(hit.mean()),proxy_hit_eligible=metrics["hit_eligible"][0],
                    h1_nll=validation[arm]["all"],h1_long_nll=validation[arm]["long_sequence"],
                    step=cr["step"],p50_step_s=cr["p50_step_s"],active_compute_phase_s=cr["compute_phase_s"],
                    checkpoint_train_wall_s=cr["checkpoint_wall_s"],parent_run_wall_s=cr["parent_run_wall_s"],
                    extra_training_params=cr["total_params"]-51_370_496,extra_inference_params=0,
                    future_heads_called=False,original_tokens=cr["original_tokens"],
                    gpu_decode_s=decoding["seconds"],cpu_reconstruction_s=cpu["seconds"],
                    match_s=matching["matching_wall_s"],endpoint_serial_s=e2e,unique_per_min=60*unique/e2e))
        assert len(result)==28
    table(REPORT/"P51_unified_experiment_summary.csv",result)
    dump("validation_nll.json",{k:{**v,"n_h1":sum(n for n,_ in val_counts[k]["all"]),
                    "n_long":sum(n for n,_ in val_counts[k]["long_sequence"])} for k,v in validation.items()})
    contrasts={}
    common=[]
    baseline=("M0","M1","M2","M5","R5")
    for dec in ("C0","C2"):
        rg=boots["R5_clock",dec]
        left=allrows["R5_clock",dec]
        for other in baseline:
            obs=boots[other,dec]
            comparison=f"R5_clock-{other}:{dec}"
            contrasts[comparison]={name:effect(rv[0],obs[name][0],rv[1],obs[name][1],name in ("unique","novel"))
                                   for name,rv in rg.items()}
            pairs=[]
            for i,(r,s) in enumerate(zip(left,allrows[other,dec],strict=True)):
                if r["eligible"] and s["eligible"] and r.get("eform_proxy") is not None and s.get("eform_proxy") is not None:
                    d=abs(r["eform_proxy"]-plan["target"])-abs(s["eform_proxy"]-plan["target"])
                    pairs.append((i,d,r,s))
            for label, selected in (
                ("both_eligible_scored",pairs),
                ("both_same_reduced_composition",[v for v in pairs if v[2]["composition"]==v[3]["composition"]])):
                if not selected:
                    common.append(dict(comparison=comparison,support=label,n=0,groups=0,rcode_mae=None,baseline_mae=None,
                                       mae_delta=None,ci_low=None,ci_high=None))
                    continue
                indices=np.asarray([v[0] for v in selected])
                values=np.asarray([v[1] for v in selected])
                delta,samp=per_group(values,np.ones(len(values),dtype=bool),group[indices],draws)
                bval=np.mean([abs(v[3]["eform_proxy"]-plan["target"]) for v in selected])
                common.append(dict(comparison=comparison,support=label,n=len(selected),groups=len(set(group[indices])),
                    rcode_mae=delta+bval,baseline_mae=bval,mae_delta=delta,ci_low=interval(samp)[0],ci_high=interval(samp)[1]))
    table(DATA/"common_support_property.csv",common)
    dump("r5_contrasts.json",contrasts)
    dump("identity_checks.json",dict(cells=len(result),requests=sum(r["requests"] for r in result),request_groups=len(gnames),
          paired_rows_per_cell=len(saved),property_formula_checked=len(formula_checks),max_proxy_formula_abs=max(formula_checks),
          unknown_observed_crystal_systems=sys_unknown,spglib_version=spglib.__version__,bootstrap_draws=len(draws)))
    property_strata(allrows,plan)


def property_strata(allrows,plan):
    values=[]
    for (arm,dec),rows in allrows.items():
        levels=defaultdict(list)
        for r in rows:
            n=r.get("n_atoms")
            es=r.get("elements") or ["unknown"]
            size="unknown"
            if n:
                size=("[01,04]","[05,08]","[09,12]","[13,16]","[17,20]",">20")[np.searchsorted([4,8,12,16,20],n)]
            for name,key_ in (("composition",r.get("composition") or "unknown"),("n_elements",len(es) if n else "unknown"),
                 ("target_system",r["target_system"]),("observed_system",r.get("observed_crystal_system","unknown")),
                 ("n_atoms",size),*(("element",e) for e in es)):
                levels[name,key_].append(r)
        for (measure,level),cohort in sorted(levels.items(),key=lambda x:tuple(map(str,x[0]))):
            elig=[r for r in cohort if r["eligible"]]
            obs=[r["eform_proxy"] for r in elig if r.get("eform_proxy") is not None]
            err=np.asarray(obs)-plan["target"]
            values.append(dict(arm=arm,decode=dec,dimension=measure,level=level,
                 cohort_requests=len(cohort),eligible=len(elig),proxy_n=len(obs),
                 proxy_mae=float(abs(err).mean()) if obs else None,
                 mean_signed_vs_target=float(err.mean()) if obs else None,hit_count=int((abs(err)<=plan["proxy_window"]).sum())))
    table(DATA/"property_strata.csv",values)
