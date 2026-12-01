"""Frozen structural catalogue when a new geometry invalidates cached witnesses."""
from collections import defaultdict
from functools import lru_cache
import csv
from pathlib import Path
import sys

import numpy as np
from pymatgen.core import Structure

from evidence96 import EXP, ROOT, hash_text, read

for package in ("P65","P27","P28","P38","P43","P18","P30"):
    experiment=next(EXP.glob(package+"_*"))
    sys.path.extend(map(str,(experiment/"src",experiment/"scripts")))


@lru_cache(maxsize=1)
def common_bank():
    from reference65 import raw_references
    corpus=raw_references()
    p81=next(EXP.glob("P81_*"))
    common=read(p81/"manifests/common_reference.json")
    def csv_rows(p):
        with p.open(newline="") as f:
            return list(csv.DictReader(f))
    train=csv_rows(ROOT/"repositories/SLICES/data/mp20/train.csv")
    manifest={q["structure_identity"]:q for q in csv_rows(p81/"manifests/P81_supervised_data_manifest.csv")}
    for item in common["added"]:
        key=item["group"]
        source=train[int(manifest[key]["original_cif_row_0based"])]
        assert source["material_id"]==item["source_material"]
        assert hash_text(source["cif"])==item["cif_sha256"]
        corpus[key]=dict(group=key,formula=item["composition"],cif=source["cif"])
    assert len(corpus)==common["unified_nominal_count"]==24500
    bank=defaultdict(list)
    for v in corpus.values():
        bank[v["formula"]].append(v)
    return bank


def rebuild(group, original):
    from geometry38 import metric,profile
    import graph65
    from reference65 import matcher,pair

    classes={}
    buckets=defaultdict(list)
    graph_buckets=defaultdict(list)
    m=matcher()
    geo=[]
    for r in group:
        if not r["reasonable"]:
            continue
        i=r["index"]
        old=original[r["id"]]
        st=Structure.from_dict(read(old["structure"])) if r["same_cif_sha"] else Structure.from_file(r["cif"],primitive=False)
        formula=st.composition.reduced_formula
        r["formula"]=formula
        if r["same_cif_sha"]:
            r["ref_common"]=old["ref"]["common"]
            r["ref_unknown"]=old["ref_unknown"]
        else:
            r.update(ref_common=None,ref_unknown=[])
            uncertain=False
            for ref in common_bank().get(formula,[]):
                try:
                    eq,one=pair(m,st,Structure.from_str(ref["cif"],fmt="cif"))
                except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError):
                    uncertain=True
                    continue
                uncertain |= bool(one)
                if eq:
                    r["ref_common"]=ref["group"]
                    break
            if uncertain and not r["ref_common"]:
                r["ref_unknown"].append("common")
        associations=[]
        r["pair_unknown"]=[]
        for j,q,previous in buckets[formula]:
            if r["same_cif_sha"] and previous["same_cif_sha"]:
                if j in old["assoc"]:
                    associations.append(j)
                continue
            try:
                eq,one=pair(m,st,q)
            except (ValueError,RuntimeError,IndexError,ArithmeticError,TypeError):
                r["pair_unknown"].append(j)
                continue
            if eq:
                associations.append(j)
            if one:
                r["pair_unknown"].append(j)
        r["assoc"]=associations
        first=min((j for j in associations if j in classes),default=i)
        classes.setdefault(first,[]).append(i)
        buckets[formula].append((i,st,r))
        if first==i:
            try:
                geo.append(profile(st))
            except (ValueError,RuntimeError) as exc:
                r["geometry_error"]=repr(exc)
        try:
            g=graph65.graph(old["raw"])
            for rep,v in graph_buckets[g.bucket]:
                if graph65.equivalent(g,v).verdict=="EQUAL":
                    r["e2_group"]=rep
                    break
            else:
                r["e2_group"]=i
                graph_buckets[g.bucket].append((i,g))
        except (ValueError,RuntimeError,AssertionError,TypeError,KeyError,IndexError) as exc:
            r["e2_error"]=repr(exc)
    for j,members in classes.items():
        r=group[j]
        r.update(unique=True,novel=not r["ref_common"] and "common" not in r["ref_unknown"])
        for p in ("ALIGNN","P0"):
            r[p+"_joint"]=r["novel"] and any(group[k][p] is not None and abs(group[k][p]-group[k]["target"])<=.35 for k in members)
    geometry=None
    if len(geo)>1:
        distances,_=metric(geo)
        geometry=float(distances[np.triu_indices(len(geo),1)].mean())
    return dict(classes=classes,e2_unique=sum(map(len,graph_buckets.values())),geometry_mean=geometry)
