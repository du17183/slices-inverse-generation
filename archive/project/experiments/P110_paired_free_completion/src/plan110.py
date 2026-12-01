import math
from collections import Counter,defaultdict
import numpy as np
from io110 import *

def key(*v):
    return digest("P110|"+"|".join(map(str,v)))

def main():
    h=protocol()
    cfg=read(W/"inference/scheduler_config.json")
    model=(W/cfg["files"]["checkpoint"]).resolve()
    assert sha(model)==cfg["service"]["checkpoint_sha256"]
    vocab=(W/cfg["files"]["vocabulary"]).resolve()
    assert sha(vocab)==cfg["service"]["vocabulary_sha256"]
    eos=read(vocab)["<"]
    qlock=read(Q/"manifests/pair_lock.json")
    source=W/"manifests/P108_prefix_group_manifest.csv"
    assert sha(source)==next(a["sha256"] for a in qlock["manifest_inputs"] if a["path"]==str(source))
    groups=defaultdict(list)
    for a in rows(source):
        if a["type"]=="same_structure_equivalent":groups[a["group_id"]].append(a)
    assert len(groups)==5201
    by=defaultdict(lambda:[[],set(),0])
    mapped={}
    for gid,rs in groups.items():
        r=rs[0]
        pos=int(r["position"])
        labels={int(v["next_token"])==eos for v in rs}
        tag="EOS" if labels=={True} else "nonEOS" if labels=={False} else "mixed"
        subset="0-63" if pos<64 else "64-127" if pos<128 else "128-255" if pos<256 else "256-414"
        for k in ((r["split"],tag,"all"),(r["split"],tag,subset)):
            by[k][0].append(pos)
            by[k][1].add(r["structure_id"])
            by[k][2]+=len(rs)
        mapped[gid]=tag
    emit(M/"historical_prefix_census.csv",(dict(split=k[0],next_type=k[1],positions=k[2],n_groups=len(v[0]),
         structures=len(v[1]),members=v[2],min_pos=min(v[0]),max_pos=max(v[0])) for k,v in sorted(by.items())))
    specimens={}
    for scope in ("pilot","test"):
        ip=Q/f"manifests/{scope}_pairs.json"
        rr=Q/f"data/{scope}_run.json"
        stash=Q/f"data/{scope}_logits.npz"
        assert sha(ip)==qlock["planned"][scope]["sha256"] and sha(stash)==read(rr)["logits_sha256"]
        with np.load(stash,allow_pickle=False) as zz:
            assert zz["logits"].shape==(len(zz["group_id"]),4,183)
            assert np.array_equal(zz["logits"][:,0],zz["logits"][:,1])
        specimens[scope]=read(ip)
        assert len(specimens[scope])==len({r["structure_sha256"] for r in specimens[scope]})
    b26=E/"P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
    pool=defaultdict(list)
    for z in rows(b26):
        if z["Band_Gap_eV"]:
            assert digest(z["CIF"])==z["CIF_SHA256"]
            pool[z["CIF_SHA256"]].append(z)
    for stage,p in specimens.items():
        for x in p:
            x["reference_next_type"]=mapped[x["group_id"]]
            value={float(z["Band_Gap_eV"]) for z in pool[x["structure_sha256"]]
              if x["material_id"] in z["Source_Material_IDs"].replace(";"," ").replace(","," ").split()}
            x["reference_gap"]=next(iter(value)) if len(value)==1 else None
            x["gap_reference"]="P26 MP20 label keyed by original CIF SHA and material ID" if len(value)==1 else None
            x["reconstruction_seed"]=int(key("p96",x["structure_id"])[:8],16)
    for label,n in (("pilot",256),("test",237)):
        assert len(specimens[label])==n
    pilot=[x for s in ("train","val") for x in sorted(
           (x for x in specimens["pilot"] if x["split"]==s),key=lambda x:key("pilot",x["structure_id"]))[:48]]
    test=specimens["test"]
    assert len(pilot)==96 and len({r["structure_sha256"] for r in pilot+test})==333
    assert len({r["reconstruction_seed"] for r in pilot+test})==333
    for keyname,panel in (("pilot",pilot),("test",test)):
        save(M/f"{keyname}_pairs.json",panel)
    save(M/"plan.json",dict(protocol_sha256=h,identity=cfg["service"],pairs={k:dict(n=len(v),sha256=sha(M/f"{k}_pairs.json"),
        distribution=dict(Counter(r["reference_next_type"] for r in v)),gap_refs=sum(r["reference_gap"] is not None for r in v))
           for k,v in (("pilot",pilot),("test",test))},checkpoint_file=str(model),source_vocabulary=str(vocab),
         P109_manifest_sha256=sha(Q/"manifests/pair_lock.json"),P108_prefix_manifest_sha256=sha(source),
         bandgap_source=str(b26),bandgap_source_sha256=sha(b26),
         policy_choices=["C2","C0"],pilot_seeds=[11001],test_seeds=[11001,11002,11003],limit=415,gpu_total_cap_s=1800))
    print(read(M/"plan.json"),flush=True)

if __name__=="__main__":main()
