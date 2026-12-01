"""Freeze source groups and independently recompare external candidate CIFs."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import hashlib
import os
import subprocess

import numpy as np

from audit_alex import split_graph
from io27 import *
from structures26 import molecule,composition_key,comparator,pair
from io26 import text_sha


def parse_structure(item):
    ident,cif=item
    s=molecule(cif)
    return ident,composition_key(s.composition),s


def compare(group):
    matcher=comparator()
    count=Counter()
    flags=[]
    for (k1,s1),(k2,s2) in combinations(group,2):
        a,b=k1.split(":")[0],k2.split(":")[0]
        if "B" not in (a,b):
            continue
        label="~".join(sorted((a,b)))
        count[label]+=1
        status=pair(matcher,s1,s2)
        if status!="DISTINCT":
            flags.append(dict(left=k1,right=k2,status=status))
    return dict(count),flags


def lengths(recs):
    words=[r["SLICES"].split() for r in recs]
    vocab=Counter(t for row in words for t in row)
    n=np.array([len(x)+1 for x in words])
    return dict(rows=len(recs),tokens=int(n.sum()),mean=float(n.mean()),percentiles=np.quantile(n,[0,.5,.9,.95,1]).tolist(),
                eos_targets=len(recs),eos_target_ratio=len(recs)/int(n.sum()),lexical_unknown_tokens=0,word_freq=dict(vocab))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    lock=subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=P26,check=True)
    subprocess.run(["sha256sum","--quiet","-c","configs/inputs.sha256"],cwd=ROOT,check=True)
    registry=ROOT/"repositories/SLICES/data/mp20/train.csv"
    mt=rows(registry)
    A=rows(P26/"reports/P26_dataset_A_manifest.csv")
    B=rows(P26/"reports/P26_dataset_B_manifest.csv")
    C_path=P26/"reports/P26_dataset_C_manifest.csv"
    allow={r["Group_ID"] for r in rows(P26/"data/p26_legacy_training_screen.csv")
            if r["Status"]=="ALLOW_ENGINEERING_PILOT_ONLY"}
    frozen_by={k:{r["Group_ID"] for r in A if r["Split"]==k} for k in ("train","val","test")}
    assert len(A)==2379 and len(B)==24668 and len(allow)==1847
    assert len({r["SLICES"] for r in B})==24668 and len({r["Group_ID"] for r in B})==24668
    assert len(set(VOCAB))==183 and sorted(VOCAB)==list(VOCAB) and SPLIT["block_size"]==WINDOW
    ap={f"F:{r['Split']}:{r['Frozen_Row']}":r for r in A}
    native={r["row_id"]:r for r in rows(P26/"data/local_encoding.csv")}
    external=[]
    overlap=[]
    entries=[(f"A-{r['Split']}:{r['Group_ID']}",r["CIF"]) for r in A]
    for r in B:
        sid,body=r["Structure_ID"],r["SLICES"]
        words=body.split()
        assert words and len(words)<WINDOW and not ({">","<"}&set(words))
        assert len(words)==int(r["SLICES_Tokens"]) and all(t in STOI for t in words)
        nodes,edges,header=split_graph(body)
        assert len(nodes)<=20 and len({n for e in edges for n in e[:2]})==len(nodes)
        assert native[sid]["status"]==r["Native_Sequence_Check"]=="PASS"
        assert native[sid]["text_sha"]==text_sha(body)
        aliases=r["Group_Members"].split("|")
        assert all(k.split(":")[1]=="train" for k in aliases)
        if sid.startswith("F:"):
            rr=ap[sid]
            assert rr["Split"]=="train" and rr["SLICES"]==body and rr["Group_ID"]==r["Group_ID"]
            assert rr["CIF_SHA256"]==r["Source_CIF_SHA256"]
            overlap.append(dict(Group_ID=r["Group_ID"],Structure_ID=sid,
                    Material_ID=rr["Source_Material_IDs"],CIF_SHA256=r["Source_CIF_SHA256"],SLICES=body))
        else:
            assert sid.startswith("M:train:") and sid in aliases and all(t.startswith("M:train:") for t in aliases)
            st=mt[int(r["Source_Row_0Based"])]
            assert sid==f"M:train:{r['Source_Row_0Based']}" and st["material_id"]==r["Source_Material_ID"]
            assert r["Source_CIF_SHA256"]==text_sha(st["cif"])
            assert not (set(aliases) & ap.keys())
            entries.append((f"B:{r['Group_ID']}",st["cif"]))
            external.append(dict(Group_ID=r["Group_ID"],Structure_ID=sid,
                    Material_ID=st["material_id"],CIF_SHA256=r["Source_CIF_SHA256"],SLICES=body))
    assert len(external)==22821 and len(overlap)==1847
    assert {r["Group_ID"] for r in overlap}==allow
    assert not {r["SLICES"] for r in external}&{r["SLICES"] for r in A}
    assert not {r["CIF_SHA256"] for r in external}&{r["CIF_SHA256"] for r in A}
    assert not {r["Material_ID"] for r in external}&{r["Source_Material_IDs"] for r in A}
    print("B_external source / token / exact identity verified",flush=True)
    gr=defaultdict(list)
    stats=Counter()
    flags=[]
    with ProcessPoolExecutor(max_workers=20) as exe:
        for ident,key,s in exe.map(parse_structure,entries,chunksize=32):
            gr[key].append((ident,s))
        for count,local in exe.map(compare,(g for g in gr.values() if len(g)>1),chunksize=32):
            stats.update(count)
            flags.extend(local)
    assert not flags,flags[:20]
    print("new bidirectional geometry comparisons",dict(stats),flush=True)
    key=lambda r:hashlib.sha256(("P27-external-split-v1|"+r["Group_ID"]).encode()).hexdigest()
    ext=sorted(external,key=key)
    cut=PLAN["pretrain_validation_groups"]
    pre_val,pre_train=ext[:cut],ext[cut:]
    serialized={}
    for name,rr in (("B_external_train",pre_train),("B_external_validation",pre_val),("B_overlap_A_train",overlap)):
        file=DATA/(name+".csv")
        tab(file,rr)
        serialized[file.name]=digest(file)
    cv={}
    for spl in ("train","val","test"):
        pack=[]
        for r in A:
            if r["Split"]!=spl or spl=="train" and r["Group_ID"] not in allow:
                continue
            pack.append(dict(Group_ID=r["Group_ID"],Structure_ID=r["Structure_ID"],
                 Material_ID=r["Source_Material_IDs"],CIF_SHA256=r["CIF_SHA256"],SLICES=r["SLICES"],
                 Energy=float(r["Formation_Energy_eV_per_atom"]),Crystal_System=r["Crystal_System"],
                 Property_Source="P26 traceable snapshot"))
        file=DATA/f"A_{spl}.csv"
        tab(file,pack)
        serialized[file.name]=digest(file)
        values=np.array([r["Energy"] for r in pack])
        assert np.isfinite(values).all()
        cv[spl]=dict(rows=len(pack),mean=float(values.mean()),sd=float(values.std()),
                    quantiles=np.quantile(values,[0,.05,.5,.95,1]).tolist(),
                    n_in_original_window=int((np.abs(values-PLAN["conditional_target"])<=PLAN["target_half_width"]).sum()))
    upstream=(P26/"reports/P26_dataset_A_manifest.csv",P26/"reports/P26_dataset_B_manifest.csv",C_path,
              P26/"data/p26_legacy_training_screen.csv",ROOT/"data/splits/split_manifest_v2.json")
    data=dict(p26_input_sha256={str(p.relative_to(ROOT)):digest(p) for p in upstream},
              source_registry_sha256=digest(registry),manifest_sha256=serialized,
              a_versions=sorted({r["Dataset_Version"] for r in A}),b_version=b_version(B),
              a_condition=cv,normalization={"mean":cv["train"]["mean"],"sd":cv["train"]["sd"]},
              b_entire=lengths(B),b_external=lengths(ext),pretrain_train=lengths(pre_train),
              pretrain_validation=lengths(pre_val),exclude_A_overlap_rows=len(overlap),
              exact_cross_overlap=0,geometry_comparisons=dict(stats),geometry_flags=flags,
              independent_structure_components=len(gr))
    dump(DATA/"data_lock.json",data)
    print("P27 DATA PASS",len(pre_train),len(pre_val),cv,flush=True)


def b_version(records):
    return sorted({r["Dataset_Version"] for r in records})


if __name__=="__main__":
    main()
