"""Restore MP-20 release labels by immutable rows and prepare nested training data."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from pymatgen.core import Composition, Element, Structure
from pymatgen.symmetry.groups import SpaceGroup
from slices.utils_wyckoff import get_space_group_num_from_letter_enc

from audit_alex import split_graph
from common81 import EXP,MP,OUT,P26,P27,P65,P76,P79,ROOT,SIZES,PLAN,fields,make_tape,save_csv,sha,textsha,read,dump,uid
from constraints import Grammar
from mask30 import Prefix,Masks
from data45 import START,START_SHA,STOI,BOS,EOS
from structures26 import composition_key,comparator,molecule,pair,encode_item

VERSION="CDVAE-MP20 exact release Git objects"
ALIAS={}
REFERENCE={}
CIF={}
PARSER=None
MASKS=None
SYSTEMMAP={}


def finite(value):
    try:
        v=float(value)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):
        return None


def attrs(r):
    return [finite(r.get(x)) for x in ("formation_energy_per_atom","band_gap")]


def count_labels(rows):
    lengths=list(map(attrs,rows))
    return dict(rows=len(rows),formation=sum(x is not None for x,y in lengths),
                band_gap=sum(y is not None for x,y in lengths),
                dual=sum(x is not None and y is not None for x,y in lengths))


def verify_sources():
    orig={q["name"]:q for q in read(OUT/"logs/cdvae_mp20_github.json")}
    info={}
    rows={}
    for split in ("train","val","test"):
        p=MP/f"{split}.csv"
        official=orig[p.name]
        actual=subprocess.check_output(["git","hash-object",str(p)],text=True).strip()
        assert (actual,p.stat().st_size)==(official["sha"],official["size"])
        rows[split]=fields(p)
        ids={r["material_id"] for r in rows[split]}
        assert len(ids)==len(rows[split]) and "" not in ids
        info[split]=dict(**count_labels(rows[split]),git_blob=actual,sha256=sha(p),url=official["html_url"])
    ids=[{r["material_id"] for r in v} for v in rows.values()]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    dump(OUT/"manifests/official_MP20_identity.json",info)
    return rows,info


def task_manifest():
    return {r["group"]:r for r in read(P79/"manifests/D100_rows.json")}


def protection():
    refs=[json.loads(l) for l in (P76/"provenance/evaluation_structures.jsonl").read_text().splitlines()]
    assert len(refs)==465 and sum("D1" in r["cohort"] for r in refs)==320
    for r in refs:
        s=Structure.from_dict(r["structure"])
        REFERENCE.setdefault(composition_key(s.composition),[]).append((r["material"],r["cohort"],s))
    return refs


def held(r):
    sector=composition_key(Composition(r["composition"]))
    if sector not in REFERENCE:
        return r["structure_id"],0,[]
    found=[]
    try:
        candidate=molecule(CIF[r["structure_id"]])
    except (ValueError,RuntimeError,UnicodeError,ArithmeticError) as e:
        return r["structure_id"],0,[dict(ref=None,disposition="PARSE_ERROR",error=repr(e))]
    matcher=comparator()
    for mid,cohort,s in REFERENCE[sector]:
        try:
            result=pair(matcher,candidate,s)
        except (ValueError,RuntimeError,TypeError,ArithmeticError,IndexError) as e:
            result="MATCHER_ERROR:"+repr(e)
        if result!="DISTINCT":
            found.append(dict(ref=mid,cohort=cohort,disposition=result))
    return r["structure_id"],len(REFERENCE[sector]),found


def lexical(row):
    global PARSER,MASKS
    if PARSER is None:
        PARSER=Grammar(STOI)
        MASKS=Masks(PARSER)
    g=Prefix(PARSER)
    text=row["slices"]
    words=text.split()
    assert len(words)==row["token_length"]-1 and len(words)<=414 and set(words)<=STOI.keys()
    assert not {">","<"}&set(words)
    elements,edges,h=split_graph(text)
    assert len(elements)<=20 and len({i for a,b,*_ in edges for i in (a,b)})==len(elements)
    assert h
    num=get_space_group_num_from_letter_enc("".join(h.split()))
    if num not in SYSTEMMAP:
        SYSTEMMAP[num]=SpaceGroup.from_int_number(num).crystal_system
    for i,w in enumerate((*words,"<")):
        if STOI[w] not in MASKS.allowed_ids(g,415-i):
            return row["structure_id"],len(elements),SYSTEMMAP[num],f"REJECT_POS_{i}",w
        g.append(w)
    assert g.phase=="ended"
    return row["structure_id"],len(elements),SYSTEMMAP[num],"PASS",None


def recover(source,known):
    base=fields(P26/"reports/P26_dataset_A_manifest.csv")
    a={r["Group_ID"]:r for r in base}
    native={r["row_id"]:r for r in fields(P26/"data/local_encoding.csv")}
    b=fields(P26/"reports/P26_dataset_B_manifest.csv")
    assert len(a)==2379 and len(b)==24668 and len(known)==1847
    p27=fields(P27/"data_manifest/A_train.csv")
    assert {r["Group_ID"] for r in p27}==set(known)
    p27_ext={r["Group_ID"] for r in fields(P27/"data_manifest/B_external_train.csv")}
    origin_f={}
    for r in b:
        if r["Structure_ID"].startswith("F:"):
            origin_f[r["Structure_ID"]]=a[r["Group_ID"]]
    receipts=[]
    aliases=[]
    for r in b:
        key=r["Structure_ID"]
        group=r["Group_ID"]
        is_anchor=key.startswith("F:")
        text=r["SLICES"]
        n=native[key]
        assert n["status"]==r["Native_Sequence_Check"]=="PASS" and textsha(text)==n["text_sha"]
        members=r["Group_Members"].split("|")
        assert key in members and all(x.split(":")[1]=="train" for x in members)
        if is_anchor:
            old=origin_f[key]
            assert old["CIF_SHA256"]==r["Source_CIF_SHA256"] and textsha(old["CIF"])==old["CIF_SHA256"]
            assert old["Engineering_Status"]=="ENGINEERING_SNAPSHOT_ELIGIBLE"
            source_keys=sorted(set(x for x in old["MP20_source_rows"].split("|") if x.startswith("M:train:")))
            assert len(source_keys)==1,(key,source_keys)
            origin=source_keys[0]
            cif=old["CIF"]
            cfg=known[group]
            assert [cfg["energy"],cfg["system"]]==[float(old["Formation_Energy_eV_per_atom"]),old["Crystal_System"]]
        else:
            assert key.startswith("M:train:") and all(x.startswith("M:train:") for x in members)
            origin=key
            cif=None
        j=int(origin.rsplit(":",1)[-1])
        originrow=source["train"][j]
        if is_anchor:
            assert originrow["material_id"] in old["Source_Material_IDs"].split("|")
            assert not r["Source_Material_ID"] or r["Source_Material_ID"]==originrow["material_id"]
        else:
            assert originrow["material_id"]==r["Source_Material_ID"]
        digest=textsha(originrow["cif"])
        if is_anchor:
            assert abs(float(old["Formation_Energy_eV_per_atom"])-float(originrow["formation_energy_per_atom"]))<=1e-10
            assert abs(float(old["Band_Gap_eV"])-float(originrow["band_gap"]))<=1e-10
        else:
            assert digest==r["Source_CIF_SHA256"] and j==int(r["Source_Row_0Based"])
            cif=originrow["cif"]
        formation,gap=attrs(originrow)
        assert formation is not None and gap is not None
        values=[]
        for x in sorted(set(members+[origin])):
            if not x.startswith("M:"):
                continue
            q=source["train"][int(x.rsplit(":",1)[-1])]
            rest=attrs(q)
            aliases.append(dict(group_id=group,representative=key,source_identity=x,material_id=q["material_id"],
                       cif_sha256=textsha(q["cif"]),formation_energy_per_atom=rest[0],band_gap=rest[1],
                       is_bound_label_source=x==origin))
            values.append(rest)
        c0=max(x[0] for x in values)-min(x[0] for x in values)
        c1=max(x[1] for x in values)-min(x[1] for x in values)
        CIF[key]=cif
        receipts.append(dict(structure_id=key,material_id=originrow["material_id"],source_dataset="CDVAE MP-20",
            source_version=VERSION,source_split="train",original_cif_path=str((MP/"train.csv").relative_to(ROOT)),
            original_cif_row_0based=j,original_cif_sha256=digest,serialized_structure_sha256=r["Source_CIF_SHA256"],
            sequence_cif_path=r["Source_CIF_Path"],sequence_cif_row_0based=int(r["Source_Row_0Based"]),slices=text,
            slices_sha256=n["text_sha"],formation_energy_per_atom=formation,band_gap=gap,formation_energy_available=True,
            band_gap_available=True,label_provenance="MP-20 official CSV literals on source-row CIF",
            source_binding="P26 bidirectional mini E3 receipt, label equality" if is_anchor else "Exact material ID and CIF byte SHA",
            calculation_protocol="Materials Project DFT snapshot as distributed by CDVAE; task/functionals/corrections not supplied",
            structure_identity=group,composition=r["Composition"],token_length=int(n["body_tokens"])+1,encoding_status=n["status"],
            anchor=is_anchor,known_external_pretrained=group in p27_ext,alias_formation_span=c0,alias_bandgap_span=c1,
            uncertain_alias_protocol=(c0>.05+1e-12 or c1>.10+1e-12)))
    assert len({r["structure_identity"] for r in receipts})==24668
    train=Counter(q["anchor"] for q in receipts)
    assert train=={True:1847,False:22821}
    save_csv(OUT/"manifests/source_label_aliases.csv",aliases)
    return receipts,base


def filter_and_replay(receipts):
    refs=protection()
    ref_ids={r["material"] for r in refs}
    by={r["structure_id"]:r for r in receipts}
    matches=[]
    count=0
    context=__import__("multiprocessing").get_context("fork")
    with ProcessPoolExecutor(max_workers=24,mp_context=context) as pool:
        for key,n,notes in pool.map(held,receipts,chunksize=48):
            q=by[key]
            count+=n
            reject=q["material_id"] in ref_ids or bool(notes)
            q["protected_match"]=bool(reject)
            q["admitted_train"]=not reject and (q["anchor"] or not q["uncertain_alias_protocol"])
            if q["anchor"] and reject:
                raise ValueError(f"Historical 1847 may expose protected structure: {key} {notes}")
            for r in notes:
                matches.append(dict(structure_id=key,**r))
        if matches:
            save_csv(OUT/"manifests/protected_matches.csv",matches)
        else:
            (OUT/"manifests/protected_matches.csv").write_text("structure_id,ref,cohort,disposition\n")
        for key,n,system,replay,detail in pool.map(lexical,receipts,chunksize=32):
            q=by[key]
            q.update(nodes=n,crystal_system=system,c2_replay=replay,c2_first_rejected_token=detail)
    print("Protected matches",len(matches),"comparisons",count,"C2 checks",len(receipts),flush=True)
    return dict(source_records=len(refs),D1=320,D3=sum("D3" in q["cohort"] for q in refs),
                e3_candidate_pairs=count,matched_or_unresolved=len(matches),
                rejected_rows=sum(q["protected_match"] for q in receipts))


def physics_smoke(receipts):
    sample=sorted([r for r in receipts if not r["anchor"]],key=lambda q:uid("reencoding-check",q["structure_id"]))[:24]
    results=[]
    for q in sample:
        key=q["structure_id"]
        ident,status,s,err=encode_item((key,molecule(CIF[key]),None))
        results.append(dict(id=key,reencode_status=status,exact_token_match=s==q["slices"],error=err))
    assert all(q["reencode_status"]=="PASS" and q["exact_token_match"] for q in results)
    dump(OUT/"manifests/representative_reencoding.json",results)


def nested(rows,known):
    originals=[q for q in rows if q["anchor"]]
    external=[q for q in rows if not q["anchor"] and q["admitted_train"]]
    assert len(originals)==1847 and all(q["admitted_train"] for q in originals)
    energy=np.quantile([q["formation_energy_per_atom"] for q in external],[.25,.5,.75]).tolist()
    tokens=np.quantile([q["token_length"] for q in external],[1/3,2/3]).tolist()
    bins=defaultdict(list)
    for r in external:
        nonmetal=any(not e.is_metal for e in Composition(r["composition"]).elements)
        key=(int(np.searchsorted(energy,r["formation_energy_per_atom"])),
             int(np.searchsorted(tokens,r["token_length"])),int(np.searchsorted([4,8],r["nodes"])),
             r["crystal_system"],int(nonmetal))
        bins[key].append(r)
    # Uniformly spaced stratified streams yield nested proportional prefixes without a new random draw at each size.
    stream=[]
    for k,b in bins.items():
        b=sorted(b,key=lambda q:uid("nested-order",k,q["structure_identity"]))
        stream.extend(((i+0.5)/len(b),uid("stratum",k),r) for i,r in enumerate(b))
    external=[r for _,_,r in sorted(stream,key=lambda q:q[:2])]
    variants=[n for n in SIZES if n<=len(originals)+len(external)]
    ceiling=len(originals)+len(external)
    if variants[-1]!=20000 and ceiling>variants[-1]+500:
        variants.append(ceiling)
    assert len(variants)>=2 and ceiling>=5000
    anchor=list(known.values())
    converted=[]
    for r in external:
        elements,edges,header=split_graph(r["slices"])
        ids=[BOS,*[STOI[w] for w in r["slices"].split()],EOS]
        roles=[0]*len(header.split())+[1]*len(elements)+[x for _ in edges for x in (2,3,4)]+[5]
        assert len(roles)==len(ids)-1
        converted.append(dict(group=r["structure_identity"],ids=ids,roles=roles,swap=[],
            energy=r["formation_energy_per_atom"],system=r["crystal_system"],
            length=len(ids),nodes=r["nodes"],composition=r["composition"]))
    selected={}
    for n in variants:
        pack=anchor+converted[:n-len(anchor)]
        order,lock=make_tape(pack,n)
        loc=OUT/"manifests"/f"D{n}_rows.json"
        dump(loc,pack)
        p=loc.with_name(f"D{n}_tape.npy")
        np.save(p,order,allow_pickle=False)
        s=loc.with_name(f"D{n}_training_lock.json")
        dump(s,dict(**lock,dataset_size=n,rows_sha256=sha(loc),tape_sha256=sha(p)))
        selected[n]=dict(groups=[q["group"] for q in pack],rows=loc.name,tape=p.name,logical_sha256=sha(s),
                         energy_quantiles=np.quantile([q["energy"] for q in pack],[0,.25,.5,.75,1]).tolist(),
                         nodes_quantiles=np.quantile([q["nodes"] for q in pack],[0,.25,.5,.75,1]).tolist(),
                         token_quantiles=np.quantile([len(q["ids"])-1 for q in pack],[0,.25,.5,.75,1]).tolist(),
                         target_support=sum(abs(q["energy"]+1)<=.35 for q in pack),exact_exposure_step=lock["step"])
        print("D",n,"exact-token step",lock["step"],"swaps",len(lock["swaps"]),flush=True)
    for a,b in zip(variants,variants[1:]):
        assert set(selected[a]["groups"])<set(selected[b]["groups"])
    dump(OUT/"manifests/P81_nested_splits.json",dict(sizes=variants,eligible_total=ceiling,sampling_seed="P81-20261127-v1 SHA256",profiles=selected,
        strata=len(bins),cutoffs=dict(energy=energy,tokens=tokens,nodes=[4,8]),source=VERSION))


def main():
    now=time.monotonic()
    assert sha(START)==START_SHA and len(STOI)==183
    source,info=verify_sources()
    known=task_manifest()
    rows,original=recover(source,known)
    print("Restored",len(rows),"published-label structure pairs",flush=True)
    matches=filter_and_replay(rows)
    physics_smoke(rows)
    nested(rows,known)
    save_csv(OUT/"manifests/P81_supervised_data_manifest.csv",rows)
    shadow={r["structure_identity"]:dict(formation_energy=r["formation_energy_available"] and r["admitted_train"],
              band_gap=r["band_gap_available"] and r["admitted_train"],dual=r["formation_energy_available"] and r["band_gap_available"] and r["admitted_train"]) for r in rows}
    dump(OUT/"manifests/property_eligibility.json",shadow)
    stats={"MP20":info,"heldout":matches,"source_row_count":len(rows),"anchor":1847,
           "recovered_external":sum(not x["anchor"] for x in rows),
           "admitted_external":sum(not x["anchor"] and x["admitted_train"] for x in rows),
           "external_alias_conflict":sum(not x["anchor"] and x["uncertain_alias_protocol"] for x in rows),
           "c2":Counter("PASS" if r["c2_replay"]=="PASS" else "REJECTED" for r in rows),
           "anchor_official_rows":sum(r["anchor"] for r in rows),
           "A_source_split":Counter(r["Split"] for r in original),
           "CPU_wall_s":time.monotonic()-now}
    dump(OUT/"manifests/recovery_receipt.json",stats)
    status=dict(host="compute-2",uuid=__import__("common81").GPU,device=0,total_gpu_s=14400)
    dump(OUT/"configs/settings.json",status)
    print(stats,flush=True)


if __name__=="__main__":
    main()
