"""Authenticate P93 inputs, prove condition admission and freeze paired requests."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from common97 import *
from data45 import BOS,EOS,STOI,SYSTEMS
from models92 import cache_for
import model

REQUIRED_P93=("protocol","final_decision","training_results","generation_results","equal_budget_results","factorial_interaction_analysis","second_innovation_recommendation")
REQUIRED_P82=("multitarget_condition_control","condition_intervention_results","training_and_checkpoint_selection")


def index(n):
    return {rel.removeprefix("./"):h for h,rel in (l.split("  ",1) for l in (P[n]/"SHA256SUMS").read_text().splitlines())}


def canonical(n,relative):
    q=P[n]/relative
    assert sha(q)==index(n)[str(relative)],q
    return q


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    code=[Path(model.__file__),ROOT/"p15_20261122/src/infer.py",*(P[93]/"src"/f for f in ("combination.py","train93.py","entry.py","env.sh"))]
    canon=[canonical(93,f"reports/P93_{x}.md") for x in REQUIRED_P93]
    canon.extend(canonical(82,f"reports/P82_{x}.md") for x in REQUIRED_P82)
    canon.extend(canonical(96,f) for f in ("reports/P96_final_decision.md","manifests/P96_final_verification.json","src/reconstruction_backend.py","src/guarded_cpu96.py"))
    datafile=canonical(81,"manifests/D20000_rows.json")
    train=read(datafile)
    energy=np.array([r["energy"] for r in train],dtype=float)
    assert len(train)==len({r["group"] for r in train})==20000 and np.isfinite(energy).all()
    support=[]
    for i,y in enumerate(TARGETS):
        use=np.abs(energy-y)<=.35
        groups=[r for r,m in zip(train,use) if m]
        comp=Counter(r["composition"] for r in groups)
        support.append(dict(target_id=f"T{i+1}",target=y,half_width=.35,training_structures=len(groups),training_compositions=len(comp),
                   all_train_compositions=len({r["composition"] for r in train}),singletons=sum(v==1 for v in comp.values()),
                   max_single_composition_count=max(comp.values()),system_counts=dict(Counter(r["system"] for r in groups)),
                   status="SUPPORTED" if len(groups)>=100 and energy.min()<=y<=energy.max() else "BLOCKED"))
    assert all(r["status"]=="SUPPORTED" for r in support)
    emit(R/"P97_training_label_support.csv",support)
    from data45 import batch
    _,_,_,p_train,_,_=batch([train[0],train[-1]])
    assert torch.equal(p_train,torch.tensor([[train[0]["energy"]],[train[-1]["energy"]]],dtype=torch.float32))
    dump(M/"training_support.json",dict(n=len(train),min=float(energy.min()),max=float(energy.max()),mean=float(energy.mean()),
            sample_std=float(energy.std(ddof=1)),quantiles=dict(zip(["p01","p05","p25","p50","p75","p95","p99"],
               np.quantile(energy,[.01,.05,.25,.50,.75,.95,.99]).tolist())),labels_sha256=sha(datafile),targets=support))
    del train
    cases={}
    admissions=[]
    seen_paths=set()
    index93=index(93)
    for seed in SEEDS:
        base=P[93]/"runs"/str(seed)
        for f in ("manifests/test_owners.json","test/configs/cases.json","manifests/selection.json","manifests/input_identity.json","configs/protocol.json"):
            q=base/f
            assert sha(q)==index93[str(q.relative_to(P[93]))],q
            canon.append(q)
        ident=read(base/"manifests/input_identity.json")
        orig=read(base/"configs/protocol.json")
        assert (orig["temperature"],orig["top_k"],orig["top_p"],orig["window"],orig["halfwidth"])==(.9,50,.9,415,.35)
        assert ident["D20000_sha256"]==sha(datafile) and ident["vocab"]==STOI and len(STOI)==183
        valpath=Path(ident["validation_path"])
        assert sha(valpath)==ident["validation_sha256"]
        canon.append(valpath)
        tape=base/"manifests"/f"D20000_seed{seed}_tape.npy"
        assert sha(tape)==ident["tape_sha256"]
        canon.append(tape)
        owner=read(base/"manifests/test_owners.json")
        selection=read(base/"manifests/selection.json")["choices"]
        specs=read(base/"test/configs/cases.json")
        for arm in ARMS:
            c=specs[owner[arm]]
            selected=selection[arm]["selected"]
            assert selected["case"]==owner[arm] and selected["step"]==c["step"]
            checkpoint=Path(c["path"])
            assert c["training_seed"]==seed and c["sha256"]==index93[str(checkpoint.relative_to(P[93]))]
            card=0 if arm in ("MLE","PRA") else 6
            if seed==9302:
                card=6-card
            c=dict(c,card=card,cohort_seed=seed)
            m=native_model(c)
            p=torch.tensor([[t] for t in TARGETS],dtype=torch.float32)
            z=torch.tensor([[BOS]*1]*4)
            sym=torch.eye(7)[:1].repeat(4,1)
            emb=m.prop_nn(p[:,None,:])+m.type_emb(torch.zeros(4,1,dtype=torch.long))
            logits=m(z,prop=p,sym=sym)[0].float()
            kv=cache_for(m)(z,p,sym)[0].float()
            assert logits.shape==(4,1,183) and torch.isfinite(logits).all() and torch.isfinite(kv).all()
            e=float((logits-kv).abs().max())
            d=[float((logits[i]-logits[i+1]).abs().max()) for i in range(3)]
            assert e<1e-4 and min(d)>1e-6
            admissions.append(dict(seed=seed,arm=arm,checkpoint=str(checkpoint),sha256=c["sha256"],step=c["step"],frozen_selection=owner[arm],
                property_input_shape=list(p.shape),embedding_shape=list(emb.shape),model_input_values=p.flatten().tolist(),
                adjacent_target_logit_maxabs=d,batch_cache_maxabs=e,passed=True))
            cases[f"{seed}_{arm}"]=c
            del m
    emit(M/"checkpoint_admission.csv",admissions)
    canon.extend(common_roster(cases,ident))
    for p in (Path(model.__file__),*map(Path,read(P[93]/"manifests/upstream_sha.json"))):
        code.append(p)
    seal(M/"inputs.sha256",canon+code)
    dump(M/"admission.json",dict(status="PASS",checks=len(admissions),targets=len(support),normalization="raw physical eV/atom, float32, one scalar",checkpoint_file_verified=True))
    print("PASS CPU admission 12 anchors; frozen 48×200",flush=True)


def common_roster(cases,ident):
    from panels82 import occupied_seed_values
    used=set(occupied_seed_values())
    scanned=[]
    for experiment in (P[82],P[92],P[93]):
        files=sorted(experiment.glob("manifests/*requests.json"))+sorted(experiment.glob("runs/*/manifests/*requests.json"))
        for p in files:
            values=read(p)
            if isinstance(values,list):
                used.update(r["rng"] for r in values if isinstance(r,dict) and "rng" in r)
            scanned.append(p)
    previous=len(used)
    rpaths=[]
    anchors=read(ident["validation_path"])
    for seed in SEEDS:
        ranked=sorted(anchors,key=lambda q:uid(seed,"system",q["group"]))
        assert len(ranked)>=40
        base=[]
        for b in range(N//BATCH):
            retry=0
            while (rng:=uid(seed,"generation-batch",b,retry)%2**32) in used:
                retry+=1
            used.add(rng)
            for j in range(BATCH):
                i=b*BATCH+j
                sample=ranked[i//5]
                base.append(dict(candidate_id=i,batch_id=b,rng=rng,target_system=sample["system"],validation_prompt_source=sample["group"],
                           crystal_group=f"P97-{seed}-B{b:02}",paired_request=f"P97-{seed}-{i:04}"))
        for i,y in enumerate(TARGETS):
            roster=[dict(q,request_id=f"{q['paired_request']}-T{i+1}",condition={"formation_energy_per_atom":y}) for q in base]
            p=M/f"requests_{seed}_T{i+1}.json"
            dump(p,roster)
            rpaths.append(p)
    dump(M/"cases.json",cases)
    dump(M/"authorization.json",dict(user_source=str(M/"user_protocol.md"),user_sha=sha(M/"user_protocol.md"),host="compute-2",
             physical_cards=CARDS,shared=True,max_gpu_s=14400,lane_caps_s={k:5400 for k in CARDS},allowed=["generation","readout"],training=False))
    dump(M/"sampling_contract.json",dict(batch=BATCH,requests_per_cell=N,total_requests=48*N,conditioning_targets=TARGETS,
              temperature=.9,top_k=50,top_p=.9,max_tokens=415,EOS=EOS,BOS=BOS,tokenizer_dim=len(STOI),
              crystal_systems=SYSTEMS,mode="C2",main="four-target equal-weight ALIGNN joint per seed",halfwidth=.35,
              prior_rngs_seen=previous,files_scanned=[str(x) for x in scanned],absolute_score_gate=None,
              no_final_effect_until_frozen_result=True))
    seal(M/"formal_requests.sha256",[M/k for k in ("cases.json","authorization.json","sampling_contract.json","prereg.md")]+rpaths)
    return scanned


if __name__=="__main__":
    main()
