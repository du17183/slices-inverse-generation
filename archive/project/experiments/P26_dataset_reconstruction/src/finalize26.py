"""Assemble quarantine, distribution and independently checked file inventory."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import csv
import json
import subprocess

import numpy as np

from io26 import HERE,ROOT,rows,load,digest,text_sha,CONTRACT,csv_out,json_out


def proof():
    aliases=rows(HERE/"data/p20_test_endpoint_matches.csv")
    graph=rows(HERE/"data/alex_frozen_test_alerts.csv")
    assert len(aliases)==5 and len(graph)==43
    group=Counter()
    union_fields=list(dict.fromkeys([
        *rows(HERE/"data/local_quarantine.csv")[0],
        *next(csv.DictReader((HERE/"data/alex_quarantine.csv").open())),
        "protected_test_groups","evidence_ref","admission",
    ]))
    alert_col="Frozen_Test_Group_ID"
    graph_lookup={int(r["Alex_Row_1Based"])-1:r[alert_col] for r in graph}
    p=HERE/"reports/P26_dataset_C_manifest.csv"
    q=p.with_suffix(".partial")
    with q.open("x",newline="") as f:
        out=csv.DictWriter(f,fieldnames=union_fields)
        out.writeheader()
        for name in ("alex_quarantine.csv","local_quarantine.csv"):
            with (HERE/"data"/name).open(newline="") as g:
                for r in csv.DictReader(g):
                    if name.startswith("alex"):
                        r["protected_test_groups"]=graph_lookup.get(int(r["source_row_0based"]),"")
                    r["admission"]="AUDIT_ONLY"
                    r["evidence_ref"]="data/"+name
                    group[r["Dataset_ID"]]+=1
                    out.writerow(r)
        for r in aliases:
            group["P26-SRC-P20-ENDPOINTS-REMAINING"]+=1
            out.writerow(dict(Dataset_ID="P26-SRC-P20-ENDPOINTS-REMAINING",
                  row_id=r["group"]+"/"+r["view"],protected_test_groups=r["test_group"],
                  source_path="experiments/P20_multiview_contrastive_cpu/data/reconstruction_remaining.jsonl.gz",
                  rejection="HELDOUT_ENDPOINT_STRUCTURE_MATCH",structure_equivalence=r["status"],
                  evidence_ref="data/p20_test_endpoint_matches.csv",admission="AUDIT_ONLY"))
        for r in rows(HERE/"data/alexandria_pbe_proof.csv"):
            group[r["Dataset_ID"]]+=1
            out.writerow(dict(Dataset_ID=r["Dataset_ID"],row_id=r["Structure_ID"],
                  source_path="experiments/P26_dataset_reconstruction/logs/remote/alex_pbe_target.body",
                  rejection="PROOF_ONLY_PINNED_BULK_AND_REFERENCE_AUDIT_PENDING",
                  exact_text_sha=text_sha(r["SLICES"]) if r["SLICES"] else "",
                  error=r["Native_Sequence_Check"],band_gap_eV=r["Band_Gap_eV"],
                  evidence_ref="data/alexandria_pbe_proof.csv",admission="AUDIT_ONLY"))
    q.rename(p)
    json_out("data/quarantine_summary.json",{"counts":dict(group),"total":sum(group.values())})


def distributions():
    a=rows(HERE/"reports/P26_dataset_A_manifest.csv")
    b=rows(HERE/"reports/P26_dataset_B_manifest.csv")
    assert len(a)==2379 and len(b)==24668
    assert all(r["Native_Sequence_Check"]=="PASS" for r in a+b)
    assert all(r["Compatible_183_415"]=="True" and r["Split"]=="train" for r in b)
    assert all(r["Eligible_Method_Strict"]=="false" for r in a)
    assert len({r["Group_ID"] for r in a})==len(a)
    assert len({r["Group_ID"] for r in b})==len(b)
    assert len({r["SLICES"] for r in b})==len(b)
    assert not {r["SLICES"] for r in a if r["Split"]!="train"}.intersection(r["SLICES"] for r in b)
    assert all(all(k.split(":")[1]=="train" for k in r["Group_Members"].split("|")) for r in b)
    assert len({r["Group_ID"] for r in a if r["Split"]=="train"}.intersection(r["Group_ID"] for r in b))==1847
    fitted_support={}
    for spl in ("train","val","test"):
        picked=[r for r in a if r["Split"]==spl]
        e=np.array([float(r["Formation_Energy_eV_per_atom"]) for r in picked])
        g=np.array([float(r["Band_Gap_eV"]) for r in picked])
        assert np.isfinite(e).all() and np.isfinite(g).all()
        t=CONTRACT["frozen_targets"]
        ne=np.abs(e-t["eform"])<=t["half_width_eform"]
        ng=np.abs(g-t["gap"])<=t["half_width_gap"]
        ebin=[-5.,-3.,-2.,-1.35,-.65,0.,5.]
        gbin=[0.,.01,.5,1.65,2.35,4.,20.]
        cell=np.histogram2d(e,g,bins=(ebin,gbin))[0].astype(int)
        assert cell.sum()==len(picked)
        fitted_support[spl]=dict(
          n=len(picked),energy_window=int(ne.sum()),gap_window=int(ng.sum()),joint=int((ne&ng).sum()),
          zero_gap=int((g==0).sum()),positive_gap=int((g>0).sum()),n_energy=len(e),n_gap=len(g),
          energy_quantiles=np.quantile(e,[0,.05,.5,.95,1]).tolist(),
          gap_quantiles=np.quantile(g,[0,.05,.5,.95,1]).tolist(),
          grid=dict(energy_bins=ebin,gap_bins=gbin,counts=cell.tolist()),
          crystal_system=dict(Counter(r["Crystal_System"] for r in picked)))
    length=np.array([int(r["SLICES_Tokens"]) for r in b])
    current=load(ROOT/"data/splits/split_manifest_v2.json")
    used=set(t for r in b for t in r["SLICES"].split())
    fit=dict(count=len(b),sources=dict(Counter(r["Source_Relation_To_A"] for r in b)),
             length_quantiles=np.quantile(length,[0,.05,.5,.95,.99,1]).tolist(),
             content_tokens=int(length.sum()),content_plus_one_eos=int(length.sum())+len(b),
             bos_and_eos_excluded_vocab_usage=len(used),
             frozen_unseen_tokens=sorted(set(current["vocab"])-used))
    json_out("data/property_distributions.json",dict(A=fitted_support,B=fit))


def inventory():
    out=[]
    gits={d:subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"repositories"/d,
                 text=True).strip() for d in ("SLICES","MatterGPT","SLICES-v4.0.2","MatGPT")}
    zone=timezone(timedelta(hours=8))
    def add(ident,loc,url,fields,structure_id,prop,method,process,cif,reference,stamp=None,version=None):
        p=ROOT/loc
        if p.is_file():
            size=p.stat().st_size
            sha=digest(p)
            mtime=datetime.fromtimestamp(p.stat().st_mtime,zone).isoformat(timespec="seconds")
        else:
            size=sha=mtime=""
        assert ident not in {x["Dataset_ID"] for x in out}
        out.append(dict(Dataset_ID=ident,Local_Path=loc,Original_URL=url,Acquisition_Time_CST=stamp or "unverified",
             Local_mtime_CST=mtime,Bytes=size,SHA256=sha,Reference=reference,Fields=fields,
             Structure_ID=structure_id,Property_Source=prop,Calculation_Method=method,
             Processing=process,CIF_Trace=cif,Dataset_Version=version or "unverified"))
    author="https://arxiv.org/abs/2408.07608"
    slices="https://doi.org/10.1038/s41467-023-42870-7"
    dc="https://github.com/txie-93/cdvae/tree/main/data/mp_20"
    za="https://zenodo.org/records/16879675"
    slices_url="https://github.com/xiaohang007/SLICES"
    mgpt_url="https://github.com/YuanNang/MatterGPT"
    repo_urls={"SLICES":slices_url,"MatterGPT":mgpt_url,"SLICES-v4.0.2":slices_url,"MatGPT":"https://github.com/devalab/matgpt"}
    for folder in ("SLICES","MatterGPT"):
        base=f"{repo_urls[folder]}/blob/{gits[folder]}/data"
        for spl in ("train","val","test"):
            add(f"P26-SRC-{folder.upper()}-MP20-{spl.upper()}",f"repositories/{folder}/data/mp20/{spl}.csv",
              f"{base}/mp20/{spl}.csv","index,material_id,formation_energy_per_atom,band_gap,pretty_formula,e_above_hull,elements,cif,spacegroup.number",
              "MP mp-/mvc- material_id","MP20 committed values","task and corrections unavailable",
              "Published source split, all CSV rows, no relabeling","embedded original snapshot CIF",
              slices+" | "+dc,version=gits[folder])
        leaf="alex_crystalnn_bandgap_nonmetal_shuffled.tar.xz"
        add(f"P26-SRC-{folder.upper()}-ALEX",f"repositories/{folder}/data/{leaf}",f"{base}/{leaf}",
            "compressed CSV with SLICES and band_gap only","absent","Alex-derived repository snapshot",
            "per-row functional/task/version absent","byte-identical archived copies, no inferred ID or partition","absent",
            author+" | "+slices,version=gits[folder])
    add("P26-SRC-V4-MINI","repositories/SLICES-v4.0.2/MatterGPT/raw_mp20_dataset_mini.csv",
        f"{slices_url}/blob/{gits['SLICES-v4.0.2']}/MatterGPT/raw_mp20_dataset_mini.csv",
        "index,material_id,formation_energy_per_atom,band_gap,pretty_formula,e_above_hull,elements,cif,spacegroup.number","mp-/mvc-",
        "MP20 labels copied at repository release","per-property task/method absent",
        "2,573 mini rows; verify against MP20 snapshot by ID and CIF SHA","embedded CIF",author,version=gits["SLICES-v4.0.2"])
    add("P26-SRC-ALEX-2COL","data/raw/alex_crystalnn_bandgap_nonmetal_shuffled.csv",f"{slices_url}/tree/{gits['SLICES']}/data",
        "SLICES,band_gap","absent","old Alex export","absent","decompressed cited archive","absent",slices)
    for leaf,fields,process in [
        ("raw/cifs_filtered.json","CIF,formation_energy_per_atom,band_gap","v4 mini filtering and primitive/reformatted CIF"),
        ("raw/train_data.csv","SLICES,formation_energy_per_atom,band_gap,crystal_system","upstream v4 train before re-grouping"),
        ("raw/val_data.csv","SLICES,formation_energy_per_atom,band_gap,crystal_system","upstream v4 validation before re-grouping"),
        ("metadata/structure_groups.csv","split,row,source_cif_index,group_id","frozen join and representative mapping"),
        ("splits/split_manifest_v2.json","vocab,split and shape metadata","fixed partition and token IDs"),
    ]+[(f"splits/{s}.csv","SLICES,formation_energy_per_atom,band_gap,crystal_system","frozen group representatives")
       for s in ("train","val","test")]:
        add("P26-SRC-DEV-"+Path(leaf).stem.upper()+("-RAW" if leaf.startswith("raw/") else ""),
          "data/"+leaf,f"{slices_url}/tree/{gits['SLICES-v4.0.2']}/MatterGPT",fields,
          "group or mapped row", "frozen MP20 legacy labels via mini","TASK_METHOD_UNVERIFIED",
          process,"embedded or source_cif_index",author,version="P14 frozen v2")
    for ident,fn,columns in [
        ("ENCODING","encoding.jsonl","group,view,split,SLICES,equivalence witness"),
        ("ENDPOINTS-PILOT","reconstruction_pilot.jsonl.gz","group,view,status,reconstructed structure dictionary"),
        ("ENDPOINTS-REMAINING","reconstruction_remaining.jsonl.gz","group,view,status,reconstructed structure dictionary")]:
        add("P26-SRC-P20-"+ident,"experiments/P20_multiview_contrastive_cpu/data/"+fn,"",
            columns,"group_id plus view_id","no new property labels","not a label source",
            "historical evidence; no P26 import","via group index or stored endpoint",author,version="P20 frozen")
    for name in ("zenodo_record","zenodo_api","zenodo_preview","zenodo_download","zenodo_content",
                 "figshare_page","figshare_api","figshare_doi","mp_api_heartbeat","mp_api_no_auth",
                 "alex_pbe_sample","alex_pbe_target","alex_release_shard"):
        base=HERE/"logs/remote"
        url=(base/(name+".url")).read_text().strip()
        acquired=(base/(name+".time")).read_text().strip()
        ident="P26-SRC-ALEXANDRIA-PBE-API" if name=="alex_pbe_target" else "P26-HTTP-"+name.upper().replace("_","-")
        addr="alex_pbe" in name
        status=" | ".join((base/(name+".status")).read_text().splitlines())
        prop="official OPTIMADE Alexandria" if addr else "no verified per-structure labels"
        method="PBE XC field; release membership and per-task protocol open" if addr else "unavailable"
        loc=(HERE/"data/alexandria_00000.json.bz2.partial" if name=="alex_release_shard" else base/(name+".body"))
        add(ident,str(loc.relative_to(ROOT)),url,
            ("ID, immutable_id, lattice, positions, species, band gap, formation energy, XC" if addr else "HTTP receipt or incomplete bytes"),
            ("immutable ID" if addr else "none"),prop,method,status,("generated from provider cell/coordinates" if addr else "not certified"),
            ("https://alexandria.icams.rub.de/datasets.html" if "alex" in name else za if "zenodo" in name else url),
            stamp=acquired,version="OPTIMADE 1.1.0" if addr else None)
    add("P26-SRC-FULL-ZENODO","UNAVAILABLE/MatterGPT_dataset.zip",za,"uninspected archive",
           "unverified","unavailable","unverified","HTTP 403, public MD5 d5c65e4faca1795d0d098ed9d3988b1b, public size 1.3 GB",
           "unverified",author,version="Zenodo v1 2025-08-15")
    add("P26-SRC-FULL-MATGPT-FIGSHARE","UNAVAILABLE/Training_dataset_alex20_with_encoding.csv",
           "https://doi.org/10.6084/m9.figshare.34330655","SLICES,e_form,band_gap_ind,crystal_system_encoded,CIF (README)",
           "unknown","metadata claim only","unverified","202 empty landing, 403 API","unverified",repo_urls["MatGPT"],version=gits["MatGPT"])
    for split in ("train","val","test"):
        left=ROOT/f"repositories/SLICES/data/mp20/{split}.csv"
        right=ROOT/f"repositories/MatterGPT/data/mp20/{split}.csv"
        assert digest(left)==digest(right)
    csv_out("reports/P26_data_provenance.csv",out)
    json_out("data/local_git_commits.json",gits)


if __name__=="__main__":
    proof()
    distributions()
    inventory()
