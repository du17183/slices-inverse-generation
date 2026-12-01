"""CPU provenance and a real causal-network test before CUDA."""
import os
import subprocess

import torch

from data44 import *
from model27 import model, read_weight, unset_condition
from event43 import serialized
from readout28 import decode_completion


def rebuild_model():
    assert sha(INIT)==INIT_LOCK["weight_sha256"]
    m=model()
    m.load_state_dict(read_weight(INIT),strict=True)
    return m


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    for directory,manifest in ((P43,"SHA256SUMS"),(HERE,"config/prereg.sha256")):
        subprocess.run(["sha256sum","--quiet","-c",manifest],cwd=directory,check=True)
    audited={}
    for name,h in LOCK["manifest_sha256"].items():
        path=P27/"data_manifest"/name
        assert sha(path)==h
        audited[str(path.relative_to(ROOT))]=h
    co=INIT_LOCK["upstream_files"]
    for k,h in co.items():
        path=ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate"/k
        assert sha(path)==h
        audited[str(path.relative_to(ROOT))]=h
    for item in (INIT, P43/"SHA256SUMS",ROOT/"experiments/baseline_eform_seed42/vocab.json",
                 ROOT/"experiments/P30_constrained_curriculum/src/mask30.py",
                 ROOT/"experiments/P30_constrained_curriculum/src/sample30.py",
                 ROOT/"experiments/P30_constrained_curriculum/src/pipeline30.py",
                 ROOT/"experiments/P28_fudge_mbr/src/readout28.py",
                 ROOT/"experiments/P38_token_level_diversity_attribution/src/geometry38.py",
                 ROOT/"experiments/P28_fudge_mbr/src/mbr28.py", ROOT/"scripts/evaluate.py",
                 ROOT/"data/splits/split_manifest_v2.json",EXP/"P16_constraint_validation/configs/design.json",ROOT/"configs/development.json",
                 ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json",
                 P27/"config/pilot.json", P27/"data_manifest/data_lock.json",
                 P27/"data_manifest/initialization_lock.json", P26/"reports/P26_dataset_A_manifest.csv"):
        audited[str(item.relative_to(ROOT))]=sha(item)
    for folder,pattern in ((ROOT/"runtime/cache/slices_nequip","*.pth"),):
        for item in sorted(folder.glob(pattern)):
            audited[str(item.relative_to(ROOT))]=sha(item)
    counts={}
    for split,size in (("B_external_train",21680),("B_external_validation",1141)):
        groups=set()
        counts[split]={"groups":size,"effective":0,"tokens":0,"D3_partial_edges":0}
        manifest={r["Group_ID"]:r for r in condition_data(split)}
        for r in external(split):
            assert r.group not in groups
            assert r.ids==[BOS,*[STOI[x] for x in manifest[r.group]["SLICES"].split()],EOS]
            groups.add(r.group)
            for arm in ARMS:
                x,y,edges=view(r,arm,1)
                assert len(x)==len(y)==len(r.ids)-1 and sum(v!=-100 for v in y)==r.k
                if arm!="M0":
                    assert [i for i in y if i!=-100]==r.arms[arm]["targets"]
            counts[split]["effective"]+=r.k
            counts[split]["tokens"]+=len(r.ids)-1
            counts[split]["D3_partial_edges"]+=r.arms["M2"]["partial_edges"]
        assert len(groups)==size and set(manifest)==groups and counts[split]["D3_partial_edges"]==0
    splits={k:condition_data(k) for k in ("A_train","A_val","A_test","B_external_train","B_external_validation")}
    for key in ("Group_ID","CIF_SHA256","Material_ID","SLICES"):
        sets={k:{r[key] for r in v if r[key]} for k,v in splits.items()}
        for i,(k,a) in enumerate(sets.items()):
            for j,(h,b) in enumerate(sets.items()):
                if i<j:
                    assert not a&b,(key,k,h,len(a&b))
    m=rebuild_model().eval()
    assert len(VOCAB)==183 and m.get_block_size()==415
    assert tuple(m.head.weight.shape)==(183,512) and tuple(m.pos_emb.shape)==(1,415,512)
    chosen=sorted(external("B_external_validation"),key=lambda r:len(r.ids))[:2]
    with torch.inference_mode(),unset_condition(m):
        causal={}
        for arm in ARMS:
            x,y,p,s,length,_=batch(chosen,arm,1)
            z=m(x,prop=p,sym=s)[0]
            # Make one token inside the answer part change, without changing any past input.
            boundary=length[0]-2
            w=x.clone()
            w[0,boundary]=BOS if w[0,boundary]!=BOS else EOS
            z_changed=m(w,prop=p,sym=s)[0]
            mse=(z[0,:boundary]-z_changed[0,:boundary]).abs().max().item()
            assert mse<=1e-6
            assert torch.equal(z,m(x,prop=p+1,sym=s+1)[0])
            assert (y[0,length[0]:]==-100).all()
            causal[arm]=mse
        torch.nn.functional.cross_entropy(z.float().reshape(-1,z.shape[-1]),y.reshape(-1)).item()
    body,eos,flag=decode_completion([chosen[0].ids[1],EOS,BOS]+[EOS]*412)
    assert (eos,flag)==(1,"OK") and body==VOCAB[chosen[0].ids[1]]
    rr=roster()
    assert len(rr)==128 and len({x["request_id"] for x in rr})==128
    dump(D/"evaluation_roster.json",rr)
    dump(D/"source_lock.json",audited)
    dump(D/"preflight.json",dict(status="PASS",pristine=str(INIT.relative_to(ROOT)),weight_sha256=sha(INIT),
         parameters=sum(p.numel() for p in m.parameters()),causal_max_error=causal,
         external=counts,conditional={k:len(splits[k]) for k in ("A_train","A_val","A_test")},
         generation_windows=128,testing_b_used_for_training=False))
    print("P44 CPU preflight",counts,causal,flush=True)


if __name__=="__main__":
    main()
