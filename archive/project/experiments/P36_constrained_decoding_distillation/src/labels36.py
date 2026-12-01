"""Check teacher evidence, reconstruct and isolate heldout or duplicate structures."""
from pathlib import Path
import sys

# Spawned workers inherit import paths set by the frozen downstream evaluator.
# Resolve the package before the project scripts can shadow it with slices.py.
_project=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(_project/"repositories/SLICES-v4.0.2/src"))
import slices.core

from collections import Counter,defaultdict
import random
import time
import warnings

import numpy as np
from pymatgen.core import Structure, Composition
from pymatgen.analysis.structure_matcher import StructureMatcher
import torch

from common36 import HERE, DATA, RUN, ROOT, P26, PLAN, CFG, SEED, STOI, VOCAB, EOS
from common36 import native, digest, read, rows, dump, csv_out, constrained_logp, rng_seed
from constraints import Grammar
from infer import filtered
from pipeline30 import Pipeline, choose_cpus
from prep_dpo31 import exact_lengths
from readout28 import decode_completion
from syntax35 import parse
from structures26 import composition_key


class StructIndex:
    def __init__(self):
        self.rows=defaultdict(list)
        self.exact=defaultdict(list)
        self.comps={}
        self.match=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
        self.known={}
        self.time=0.
        for row in rows(P26/"reports/P26_dataset_A_manifest.csv"):
            split=row["Split"]
            if split not in ("train","val","test"):
                continue
            key=composition_key(Composition(row["Composition"]))
            self.rows[key,split].append(row)
            if split in ("val","test"):
                self.exact[row["SLICES"]].append((split,row["Group_ID"]))
        self.sizes={s:sum(len(v) for (_,split),v in self.rows.items() if split==s)
                    for s in ("train","val","test")}

    def compare(self,s,fold):
        t=time.monotonic()
        key=composition_key(s.composition),fold
        if key not in self.known:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.known[key]=[(r["Group_ID"],Structure.from_str(r["CIF"],fmt="cif")) for r in self.rows[key]]
        hits,single=[],[]
        for gid,p in self.known[key]:
            one,two=self.match.fit(s,p),self.match.fit(p,s)
            if one and two:
                hits.append(gid)
            elif one or two:
                single.append(gid)
        self.time+=time.monotonic()-t
        return hits,single

    def nonrecon_possible_overlap(self,comp):
        return bool(self.rows[comp,"val"] or self.rows[comp,"test"])


def load_struct(r):
    return Structure.from_dict(read(HERE/r["evidence_dir"]/r["structure_json"]))


def audit_probabilities():
    torch.set_num_threads(4)
    begin=time.monotonic()
    folder=RUN/"teacher"
    files=rows(folder/"probability_manifest.csv")
    raws=read(folder/"all_raw.json")
    assert len(files)==len(raws) and len({r["sample_id"] for r in raws})==len(raws)
    filesets=defaultdict(list)
    for r,m in zip(raws,files,strict=True):
        assert r["sample_id"]==m["sample_id"] and str(r["prob_row"])==m["prob_row"]
        filesets[m["prob_path"]].append(r)
    counts=Counter()
    errors=defaultdict(float)
    gate_eps=3e-6
    outputs=[]
    for file,recs in sorted(filesets.items()):
        path=folder/file
        checksum=digest(path)
        assert all(r["prob_sha"]==checksum for r in recs)
        with np.load(path,allow_pickle=False) as a:
            logit=a["logits"]
            support=a["legal"]
            active=a["active"]
            q=a["kd_logp"]
            sampling=a["sample_logp"]
            chosen=a["chosen_logp"]
            draws=a["drawn"]
            assert list(a["sample_id"])==[r["sample_id"] for r in recs]
            assert len(recs)==len(logit)==len(active)==len(a["length"])
            z=torch.from_numpy(logit[active])
            m=torch.from_numpy(support[active])
            kd_from_source=constrained_logp(z,m,PLAN["T_kd"]).exp()
            sampler_from_source=filtered((z/CFG[0]).masked_fill(~m,-torch.inf),*CFG[1:]).softmax(-1)
            q_prob=np.exp(q[active])
            s_prob=np.exp(sampling[active])
            assert np.isfinite(q_prob).all() and np.isfinite(s_prob).all()
            assert not q_prob[~m.numpy()].any() and not s_prob[~m.numpy()].any()
            errors["kd_prob_abs"]=max(errors["kd_prob_abs"],float(np.max(np.abs(q_prob-kd_from_source.numpy()))))
            errors["sample_prob_abs"]=max(errors["sample_prob_abs"],float(np.max(np.abs(s_prob-sampler_from_source.numpy()))))
            for j,r in enumerate(recs):
                h=int(a["length"][j])
                seq=r["raw_generated_ids"]
                assert h==len(seq)==len(r["prefix_states"]) and h==int(active[j].sum())
                assert draws[j,:h].tolist()==seq
                assert support[j,np.arange(h),seq].all()
                assert np.array_equal(chosen[j,:h],sampling[j,np.arange(h),seq])
                assert np.isfinite(chosen[j,:h]).all()
                body,first,status=decode_completion(r["token_ids"])
                assert first==r["first_eos"] and (body or "")==r["slices"] and status==r["readout_status"]
            counts.update(requests=len(recs),active_tokens=int(active.sum()),
                         distinct_positions=int(np.count_nonzero(np.max(np.abs(q_prob-s_prob),axis=1)>gate_eps)),
                         support_changed_positions=int(np.count_nonzero(np.any((q_prob>0)!=(s_prob>0),axis=1))))
            outputs.append(dict(path=file,sha=checksum,shape=list(logit.shape),dtype=str(logit.dtype),n=len(recs)))
    passed=all(v<=gate_eps for v in errors.values()) and counts["requests"]==len(raws)
    dump(DATA/"teacher_distribution_receipt.json",dict(counts=counts,max_errors=errors,files=outputs,passed=passed,
         elapsed_s=time.monotonic()-begin,tol=gate_eps))
    if not passed:
        raise ValueError("Reconstructed teacher/sampling probability does not agree")


def evaluate_raw(raw,out):
    t=time.monotonic()
    # The frozen workers only see the C2 request and pinned local reconstructors.
    pool=Pipeline(out/"worker_runtime",PLAN["cpu_workers"],PLAN["cpu_workers"]*2,
                  choose_cpus(0,PLAN["cpu_workers"]))
    try:
        for r in raw:
            pool.send(out/"endpoint",r)
        result=pool.drain()
        assert len(result)==len(raw)
        for r in result:
            r["evidence_dir"]=str((out/"endpoint").relative_to(HERE))
        dump(out/"outcomes.json",result)
    finally:
        pool.close()
    dump(out/"cpu_timing.json",dict(wall_s=time.monotonic()-t,
         worker_cpu_s=sum(r["worker_cpu_s"] for r in result),warm_seconds=pool.warm_seconds,
         workers=PLAN["cpu_workers"]))
    return result


def identify(all_rows):
    g=Grammar(STOI)
    ref=StructIndex()
    composition={}
    for r in all_rows:
        if r["parse_ok"] and r["eos_prefix_legal"] and r["readout_status"]=="OK":
            _,atoms,_=parse(r["slices"].split(" "),g)
            composition[r["sample_id"]]=composition_key(Composition(Counter(atoms)))
    singleton=Counter(composition.values())
    by_formula=defaultdict(list)
    seen_string={}
    tagged=[]
    for r in sorted(all_rows,key=lambda row:row["candidate_id"]):
        sid=r["sample_id"]
        admitted=r["eos_prefix_legal"] and r["parse_ok"] and r["readout_status"]=="OK"
        comp=composition.get(sid)
        meta=dict(sample_id=sid,source_condition_id=r["condition_id"],target=r["condition"]["formation_energy_per_atom"],
                  system=r["target_system"],D1_raw=bool(admitted),D2_raw=bool(admitted and r["reasonable"]),
                  D3_raw=bool(admitted and r["prob_path"]),D4_raw=bool(admitted and not r["full_reconstruction"]),
                  D5=False,D1=False,D2=False,D3=False,D4=False,assignment="PARSE_OR_C2_FAIL",
                  structure_id=None,heldout_groups=[],train_groups=[],reconstruction_status=r["status"])
        endpoint=None
        if admitted:
            text=r["slices"]
            if text in ref.exact:
                meta.update(assignment="HELDOUT_EXACT",heldout_groups=ref.exact[text],D5=True)
            elif "timeout" in (str(r.get("error",""))+str(r.get("status",""))).lower():
                meta.update(assignment="INFRASTRUCTURE_TIMEOUT",D5=True)
            elif r["full_reconstruction"]:
                endpoint=load_struct(r)
                if comp!=composition_key(endpoint.composition):
                    meta.update(assignment="COMPOSITION_MISMATCH",D5=True)
                else:
                    vv,vo=ref.compare(endpoint,"val")
                    tt,to=ref.compare(endpoint,"test")
                    meta["heldout_groups"]=[["val",k] for k in vv+vo]+[["test",k] for k in tt+to]
                    if vv or tt:
                        meta.update(assignment="HELDOUT_GEOMETRY",D5=True)
                    elif vo or to:
                        meta.update(assignment="UNCERTAIN_HELDOUT_MATCH",D5=True)
                    else:
                        meta["train_groups"]=ref.compare(endpoint,"train")[0]
                        meta.update(assignment="ADMIT_RECONSTRUCTED")
            elif ref.nonrecon_possible_overlap(comp) or singleton[comp]!=1:
                meta.update(assignment="UNRESOLVED_STRUCTURE_IDENTITY",D5=True)
            else:
                meta.update(assignment="ADMIT_WITH_DISJOINT_COMPOSITION")
            if meta["assignment"].startswith("ADMIT"):
                duplicate=seen_string.get(text)
                if duplicate is None and endpoint is not None:
                    for old,st in by_formula[comp]:
                        a,b=ref.match.fit(st,endpoint),ref.match.fit(endpoint,st)
                        if a and b:
                            duplicate=old
                            break
                        if a!=b:
                            meta.update(assignment="UNRESOLVED_WITHIN_POOL_MATCH",D5=True)
                            break
                if duplicate is not None:
                    meta.update(assignment="DUPLICATE",structure_id=duplicate)
                if meta["assignment"].startswith("ADMIT"):
                    identity="P36:"+sid
                    seen_string[text]=identity
                    if endpoint is not None:
                        by_formula[comp].append((identity,endpoint))
                    meta.update(D1=True,D2=r["reasonable"],D3=True,D4=endpoint is None,structure_id=identity,
                                ids=r["raw_generated_ids"],prob_file=r["prob_path"],prob_sha=r["prob_sha"],
                                prob_row=r["prob_row"])
        tagged.append(meta)
    counts=dict(Counter(m["assignment"] for m in tagged))
    sums={k:sum(bool(x[k]) for x in tagged) for k in ("D1_raw","D2_raw","D3_raw","D4_raw","D1","D2","D3","D4","D5")}
    summaries=dict(N=len(tagged),groups=len({x["source_condition_id"] for x in tagged}),counts=counts,
                 datasets=sums,references=ref.sizes,structure_match_s=ref.time,
                 D1_not_D2=sums["D1"]-sums["D2"],seed=SEED)
    dump(DATA/"teacher_candidate_manifest.json",tagged)
    dump(DATA/"teacher_data_receipt.json",summaries)
    print("Teacher data",summaries,flush=True)
    return tagged,summaries


def schedule(tagged,summaries):
    if (summaries["datasets"]["D1"] < PLAN["minimum_d1"] or summaries["datasets"]["D2"] < PLAN["minimum_d2"]
            or summaries["D1_not_D2"] < PLAN["minimum_d1_not_d2"]):
        dump(DATA/"schedule_failure.json",dict(reason="Teacher D1/D2 size or contrast floor",sums=summaries))
        raise ValueError("Insufficient eligible D1/D2 pools")
    ref={x["sample_id"]:x for x in native("train")}
    eligible={r["sample_id"]:r for r in tagged if r["D1"]}
    positive={i:r for i,r in eligible.items() if r["D2"]}
    rng=random.Random(rng_seed("pack"))
    size=PLAN["updates"]*PLAN["batch_size"]
    def cycles(keys):
        seq=list(keys)
        out=[]
        while len(out)<size:
            deck=seq.copy()
            rng.shuffle(deck)
            out.extend(deck)
        return out[:size]
    d1=cycles(eligible)
    assert set(d1)==set(eligible)
    scopes=(
      ("system × integer-eV Eform bin",lambda r:(r["system"],int(np.floor(r["target"])))),
      ("system only",lambda r:r["system"]),
    )
    errors=[]
    for scheme,group_key in scopes:
        sections=defaultdict(list)
        for i,s in enumerate(d1):
            sections[group_key(eligible[s])].append(i)
        assigned={"K1":[None]*size,"K2":[None]*size}
        try:
            for k,indices in sorted(sections.items(),key=str):
                lengths=[len(eligible[d1[i]]["ids"]) for i in indices]
                for arm,source in (("K1",ref),("K2",positive)):
                    pool={i:{"target_ids":r["ids"]} for i,r in source.items() if group_key(r)==k}
                    if not pool:
                        raise ValueError(f"{arm} lacks support in stratum {k}")
                    for p,s in zip(indices,exact_lengths(pool,lengths,rng),strict=True):
                        assigned[arm][p]=s
            break
        except ValueError as error:
            errors.append(dict(scheme=scheme,error=str(error)))
    else:
        dump(DATA/"schedule_failure.json",dict(reason="No fair fixed-token matched schedule",attempts=errors))
        raise ValueError("No exact-token and condition-stratified control support")
    assigned.update(K3=d1,K4=d1.copy())
    def stats(db,s):
        ls=np.array([len(db[i]["ids"]) for i in s])
        x=np.array([db[i]["target"] for i in s])
        return dict(rows=len(s),tokens=int(ls.sum()),steps=PLAN["updates"],unique=len(set(s)),
                 length_mean=float(ls.mean()),length_quantiles=np.quantile(ls,[0,.1,.25,.5,.75,.9,1]).tolist(),
                 energy_mean=float(x.mean()),energy_quantiles=np.quantile(x,[0,.25,.5,.75,1]).tolist(),
                 systems=Counter(db[i]["system"] for i in s),strata=Counter(str(group_key(db[i])) for i in s),
                 non_positive=sum(db[i].get("D2") is False for i in s))
    audit={a:stats(ref if a=="K1" else eligible,s) for a,s in assigned.items()}
    assert len({(x["rows"],x["tokens"],x["steps"]) for x in audit.values()})==1
    assert all(audit[k]["strata"]==audit["K3"]["strata"] for k in audit)
    dump(DATA/"schedules.json",assigned)
    dump(DATA/"training_schedule_lock.json",dict(source_sha=digest(DATA/"teacher_candidate_manifest.json"),
         schedule_sha=digest(DATA/"schedules.json"),scheme=scheme,attempts=errors,arm_stats=audit))
    print("Matched schedule",scheme,{a:(x["rows"],x["tokens"],x["non_positive"]) for a,x in audit.items()},flush=True)


def main():
    audit_probabilities()
    out=RUN/"teacher"
    outcomes=evaluate_raw(read(out/"all_raw.json"),out)
    tagged,summary=identify(outcomes)
    schedule(tagged,summary)


if __name__=="__main__":
    main()
