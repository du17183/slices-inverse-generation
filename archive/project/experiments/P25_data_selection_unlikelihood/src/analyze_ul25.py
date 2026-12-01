"""Use the frozen P17 geometry, novelty, proxy, and diversity definitions."""
from collections import defaultdict
import json

from analysis_p17 import (SpacegroupAnalyzer, Structure, StructureMatcher, aggregate, fingerprint,
                          parse, read_training, reduce_structure)
import numpy as np

from common25 import CFG, HERE, read, write
from train_ul25 import ARMS, SEED, UL
from negative25 import sequence_label
from core import vocab_for
from constraints import Grammar


def paired(left,right,metric):
    assert [x["crystal_group"] for x in left]==[x["crystal_group"] for x in right]
    a,b=(np.asarray([r[metric] for r in which]) for which in (left,right))
    assert np.array_equal(a[:,1],b[:,1])
    eligible=a[:,1]>0
    delta=a[eligible,0]-b[eligible,0]
    n=a[eligible,1]
    rng=np.random.default_rng(CFG["boot_seed"])
    sample=rng.integers(len(n),size=(CFG["boot_reps"],len(n)))
    return dict(estimate=float(delta.sum()/n.sum()),groups=len(n),tokens=int(n.sum()),
         interval=np.percentile(delta[sample].sum(1)/n[sample].sum(1),[2.5,97.5]).tolist())


def analyze():
    train=read_training()
    grammar=Grammar(vocab_for("joint",SEED))
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True)
    by_arm={}
    rows=[]
    timing={}
    for arm in ARMS:
        parent=HERE/"runs"/str(SEED)/arm/"generation"
        receipt=read(parent/"timing.json")
        for dec in ("C0","C2"):
            representatives=defaultdict(list)
            one_arm=[]
            cached=receipt["seconds"]
            timing[arm,dec]=sum(v for k,v in cached.items() if k.startswith(dec))
            for index in range(UL["generation_n"]//UL["generation_batch"]):
                gen=parent/f"{dec}_{index}.jsonl"
                out=gen.with_suffix("")/"evaluation"
                raw=[json.loads(x) for x in gen.read_text().splitlines()]
                structures=read(out/"outcomes.json")
                proxies=[json.loads(x) for x in (out/"proxy.jsonl").read_text().splitlines()]
                for a,r,p in zip(raw,structures,proxies,strict=True):
                    assert a["sample_id"]==p["sample_id"]==r["sample_id"]
                    assert a["token_ids"]==r["token_ids"] and len(a["token_ids"])==415
                    assert a["weight_sha"]==receipt["weight_sha"]
                    row={k:a.get(k) for k in ("sample_id","condition","target_system","rng_seed","candidate_id",
                                              "first_eos","content_tokens","masked_steps","dead_step","n_nodes")}
                    row.update(arm=arm,decoder=dec,weight_sha=a["weight_sha"],
                        syntax=r["syntax_valid"],parsed=r["parse_ok"],graph=r["native_graph_ok"],
                        reconstructed=r["full_reconstruction"],reasonable=r["reasonable"],hit=p["hit"],
                        unique=False,novel_unique=False,coverage=False,fingerprint=None,
                        evaluated_sys=None,composition=r.get("composition"),proxy_status=p["status"],
                        proxy_values=p["values"],proxy_errors=p["errors"],absolute_errors=p.get("absolute_errors",{}),
                        recon_status=r["status"],error=r.get("error"),
                        stage_times=r["stage_wall"],cpu_wall_s=r["wall_s"],proxy_wall_s=p["wall_s"])
                    end=a["first_eos"]
                    body=a["token_ids"][:] if end is None else a["token_ids"][:end]
                    ngen=max(0,len(body)-3)
                    seen=len({tuple(body[j:j+4]) for j in range(ngen)})
                    cert=sequence_label(grammar,body+[grammar.stoi["<"]] if end is not None else body,0)
                    row.update(rep4=(ngen-seen)/ngen if ngen else 0., certificate=cert,
                        premature_eos=bool(cert is not None and cert["reason"]=="premature_eos"),
                        no_eos=end is None, raw_first_eos_tokens=len(body))
                    if r["parse_ok"]:
                        _,_,atoms,_,present=parse(a["slices"].split())
                        row["coverage"]=len(present)==len(atoms)
                    if r["reasonable"]:
                        s=reduce_structure(Structure.from_dict(read(out/r["structure_json"])))
                        label=s.composition.reduced_formula
                        cluster=representatives[label]
                        row["unique"]=not any(matcher.fit(s,x) for x in cluster)
                        if row["unique"]:
                            cluster.append(s)
                            row["novel_unique"]=not any(matcher.fit(s,x) for x in train[label])
                        try:
                            row["evaluated_sys"]=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5).get_crystal_system()
                        except Exception as exc:
                            row["symmetry_error"]=repr(exc)
                        try:
                            row["fingerprint"]=fingerprint(s)
                        except Exception as exc:
                            row["fingerprint_error"]=repr(exc)
                    one_arm.append(row)
            assert len(one_arm)==UL["generation_n"]
            rows.extend(one_arm)
            by_arm[arm,dec]=one_arm
    write(HERE/"data/per_request.json",rows)
    assert len({r["sample_id"] for r in rows})==len(rows)
    metrics=[]
    for (arm,dec), rr in by_arm.items():
        for x,y in zip(rr,by_arm["U0",dec],strict=True):
            assert all(x[k]==y[k] for k in ("candidate_id","condition","target_system","rng_seed"))
        summary=aggregate(rr,timing[arm,dec],{"seed":SEED,"task":CFG["initial_task"],"arm":arm,"decoder":dec})
        metrics.append(summary)
        summary.update(ngram_repeat4=float(np.mean([r["rep4"] for r in rr])),
            early_eos_certified=sum(r["premature_eos"] for r in rr),
            missing_eos=sum(r["no_eos"] for r in rr),
            certificate_invalid=sum(r["certificate"] is not None for r in rr),
            raw_length_mean=float(np.mean([r["raw_first_eos_tokens"] for r in rr])))
    effects={}
    for decoder in ("C0","C2"):
        for arm,control in (("U1","U0"),("U2","U0"),("U2","U1"),("U3","U0")):
            result={}
            for key in ("reasonable","unique","hit","premature_eos","rep4"):
                raw=np.asarray([float(a[key])-float(b[key]) for a,b in
                       zip(by_arm[arm,decoder],by_arm[control,decoder],strict=True)])
                batch=raw.reshape(-1,UL["generation_batch"]).mean(1)
                g=np.random.default_rng(CFG["boot_seed"])
                idx=g.integers(len(batch),size=(CFG["boot_reps"],len(batch)))
                ci=np.percentile(batch[idx].mean(1),[2.5,97.5]).tolist()
                result[key]={"point":float(raw.mean()),"ci95":ci,"blocks":len(batch)}
            effects[f"{decoder}:{arm}-{control}"]=result
    return metrics,effects


def training():
    output={}
    rows={}
    for arm in ARMS:
        folder=HERE/"runs"/str(SEED)/arm
        run=read(folder/"training.json")
        final=read(folder/f"validation_{run['steps']:03}.json")
        output[arm]=run
        rows[arm]=final["groups"]
    contrasts={
        f"{arm}-{base}":{key:paired(rows[arm],rows[base],key) for key in rows[arm][0] if key not in
              ("actual_tokens","crystal_group")}
        for arm,base in (("U1","U0"),("U2","U0"),("U2","U1"),("U3","U0"))}
    return output,contrasts


def decision(gen,validation):
    results={}
    for arm,bases in (("U2",("U0","U1")),("U3",("U0",))):
        compare=validation[f"{arm}-U0"]
        tests={
            "full_guard":compare["full"]["estimate"]<=UL["max_mean_nll_harm"],
            "eos_guard":compare["eos"]["estimate"]<=UL["max_eos_nll_harm"],
        }
        for dec in ("C0","C2"):
            for base in bases:
                d=gen[f"{dec}:{arm}-{base}"]["unique"]
                tests[f"{dec}-{base}"]=d["point"]>0 and d["ci95"][0]>0
        results[arm]=dict(passed=all(tests.values()),checks=tests)
    return results


def main():
    generations,generation_contrasts=analyze()
    val,contrasts=training()
    gates=decision(generation_contrasts,contrasts)
    write(HERE/"data/generation_comparison.json",dict(metrics=generations,contrasts=generation_contrasts))
    write(HERE/"data/ul_results.json",dict(training=val,contrasts=contrasts,gates=gates))


if __name__=="__main__":
    main()
