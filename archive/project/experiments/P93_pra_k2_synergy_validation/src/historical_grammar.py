"""Classify blocked argmaxes by replaying the saved sequences, without sampling."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from constraints import Grammar
from data45 import BOS, EOS, STOI, SYSTEMS
from diagnostics93 import load_case
from mask30 import Masks, Prefix
from prep import ROOT, dump, read, sha


@torch.inference_mode()
def arm_run(arm):
    torch.set_num_threads(2)
    _,net,conf,run,sel=load_case(9201,arm,True)
    paths=sorted((run/"test/generation"/sel).glob("block_*.json"))
    requests=[r for p in paths for r in read(p)["records"]]
    assert len(requests)==300 and all(r["weight_sha"]==conf["sha256"] for r in requests)
    grammar=Grammar(STOI)
    masks=Masks(grammar)
    roles={STOI[w]:kind for kind, words in (
        ("ELEMENT",grammar.elements),("INDEX",grammar.indices),("IMAGE",grammar.labels)) for w in words}
    roles[EOS]="EOS"
    details=[]
    categories=Counter()
    for i in range(0,len(requests),5):
        subset=requests[i:i+5]
        lens=[r["first_eos"]+1 if r["first_eos"] is not None else 415 for r in subset]
        matrix=[([BOS]+q["token_ids"])[:max(lens)] for q in subset]
        x=torch.tensor(matrix)
        p=torch.tensor([[z["condition"]["formation_energy_per_atom"]] for z in subset],dtype=torch.float32)
        s=torch.eye(7)[[SYSTEMS.index(z["target_system"]) for z in subset]]
        pred=net(x,prop=p,sym=s)[0].float().argmax(-1).tolist()
        for r,z,n in zip(subset,pred,lens,strict=True):
            state=Prefix(grammar)
            blocked=[]
            active=capped=0
            for t0,(id_,top) in enumerate(zip(r["token_ids"][:n],z[:n],strict=True)):
                legal=masks.allowed_ids(state,415-t0)
                if not legal:
                    assert r["dead_step"]==t0
                    break
                assert id_ in legal,(r["request_id"],t0,id_)
                active+=1
                capped+=int(state.phase=="atoms" and state.n>=len(grammar.indices) and top in masks.atom_ids)
                if top not in legal:
                    role=roles.get(top,"HEADER_OR_RESERVED")
                    if role=="INDEX":
                        j=masks.index_ids.index(top)
                        role=("INDEX_OUT_OF_RANGE" if j>=state.n
                              else "INDEX_WRONG_PHASE" if state.phase not in ("atoms","edge","second")
                              else "INDEX_BUDGET")
                    if role=="ELEMENT" and state.phase=="atoms" and state.n>=len(grammar.indices):
                        role="ELEMENT_AT_CAP"
                    categories[(state.phase,role)]+=1
                    blocked.append(dict(position=t0,phase=state.phase,category=role,word=grammar.itos[top],n=state.n))
                state.append(grammar.itos[id_])
            assert active==r["masked_steps"]
            details.append(dict(request_id=r["request_id"],active=active,blocked=blocked,cap=capped,
                                gpu_blocked=r["changed_top_choice"],gpu_cap=r["raw_argmax_element_at_cap_steps"]))
    report=dict(arm=arm,checkpoint_sha=conf["sha256"],blocks={str(p):sha(p) for p in paths},n=len(details),
        active=sum(r["active"] for r in details),gpu_total=sum(r["gpu_blocked"] for r in details),
        cpu_total=sum(len(r["blocked"]) for r in details),
        mismatched_counts=sum(r["gpu_blocked"]!=len(r["blocked"]) or r["cap"]!=r["gpu_cap"] for r in details),
        classifications=[dict(phase=p,role=k,n=n) for (p,k),n in sorted(categories.items())],requests=details)
    dump(ROOT/"manifests"/"references"/"9201"/f"{arm}_saved_prefix_replay.json",report)
    print("C2 MASK REPLAY",arm,report["gpu_total"],report["cpu_total"],report["mismatched_counts"],flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(arm_run,("MLE","K2","PRA")))
