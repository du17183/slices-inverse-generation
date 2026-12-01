"""Finite CPU SLI2Cry panel. No model generation. No edits to the upstream decoder."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure
from slices.core import SLICES
from periodic_graph_validator import parse_text
from exact_rank import analyze,edge_key

p=Path(os.environ["P4"])
bank=Path(os.environ["BANK"])
exps=Path(os.environ["EXP"])
sys.path.insert(0,str(bank/"scripts"))
import decode_candidates as decoder

up=bank/"upstream/MatterGPT"
raw=json.loads((up/"0_dataset/cifs_filtered.json").read_text())
p2=json.loads((exps/"20261121_compute-1_pgcd_p2/results/cif_graph_cases.json").read_text())
p3=json.loads((exps/"20261121_compute-1_pgcd_p3/audit/production_horizon_counterexample.json").read_text())
split=json.loads((bank/"p15_20261120/configs/split_manifest_v2.json").read_text())
train={g["representative"] for g in split["groups"] if g["split"]=="train"}
out=p/"reconstruction"
checker=SLICES(relax_model="none")


def sha(s):
    return sha256(s.encode()).hexdigest()


def serialize(s, edges):
    return checker.get_slices4([a.specie.symbol for a in s],
                               [(i,j) for i,j,_ in edges],[t for _,_,t in edges],None).strip()


def setup(phase):
    panel=[]
    if phase=="initial":
        assert sha(p3["source"])==p3["sha256"]
        panel.append(("P3_R0_413",p3["source"],None,"synthetic gauge-consistent K17 subgraph"))
        for c in p2["cases"]:
            if c["rank"]>=3:
                continue
            idx=c["cif_index_zero_based"]
            cif=raw[idx]["cif"]
            assert sha(cif)==c["cif_sha256"]
            solid=Structure.from_str(cif,fmt="cif")
            a,b,t,_=solid.get_neighbor_list(c["cutoff_A"],exclude_self=True)
            edges=sorted({edge_key(int(i),int(j),tuple(map(int,v))) for i,j,v in zip(a,b,t,strict=True)})
            txt=serialize(solid,edges)
            assert sha(txt)==c["text_sha256"]
            panel.append((f"P2_distance_{idx}",txt,idx,f"P2 distance {c['cutoff_A']} Å"))
        controls=json.loads((bank/"results/baseline/reference_controls/manifest.json").read_text())
        controls=sorted((v for v in controls if v["reference_index"] in train),
                        key=lambda v:(len(v["SLICES"].split()),v["candidate_id"]))[:2]
        panel.extend((r["candidate_id"],r["SLICES"].strip(),r["reference_index"],"original stored SLICES")
                      for r in controls)
    elif phase=="mixed_component":
        entries=(p/"periodic_rank/structures.jsonl").read_text().splitlines()
        data=[json.loads(line) for line in entries]
        mixed=[r for r in data if len(set(c["rank"] for c in r["official"]["components"]))>1]
        assert len(mixed)==1
        idx=mixed[0]["id"]
        group=next(g for g in split["groups"] if g["representative"]==idx)
        _,fold,index=next(x for x in group["original_alias_rows"] if x[0]==idx)
        with (up/f"0_dataset/{fold}_data.csv").open() as f:
            origin=list(csv.DictReader(f))[index]["SLICES"].strip()
        assert sha(origin)==mixed[0]["slices_sha256"]
        panel.append((f"CIF{idx}_ARCHIVED_MIXED",origin,idx,"archived native mixed-dimensional graph"))
    elif phase=="matched_rank0_diagnostic":
        evidence=json.loads((out/"rank0_screen_mininn.json").read_text())
        idx=evidence["review"][0]["cif_id"]
        m=SLICES(graph_method="mininn",relax_model="none")
        s=Structure.from_str(raw[idx]["cif"],fmt="cif")
        sg=m.structure2structure_graph(s)
        edges=[(u,v,tuple(int(x)-int(y) for x,y in zip(d["to_jimage"],d.get("from_jimage",(0,0,0)),strict=True)))
               for u,v,d in sg.graph.edges(data=True)]
        group=next(g for g in split["groups"] if g["representative"]==idx)
        _,fold,index=next(x for x in group["original_alias_rows"] if x[0]==idx)
        with (up/f"0_dataset/{fold}_data.csv").open() as f:
            origin=list(csv.DictReader(f))[index]["SLICES"].strip()
        panel.extend(((f"CIF{idx}_MININN_R0",serialize(s,edges),idx,"native-rejected alternate graph, diagnostic override"),
                      (f"CIF{idx}_ORIGINAL_R3",origin,idx,"same CIF, archived native graph")))
    else:
        rows=[json.loads(line) for line in (p/"periodic_rank/structures.jsonl").read_text().splitlines()]
        assert len(rows)==2379
        for method in ("econnn","crystalnn","brunnernn","mininn"):
            m=SLICES(graph_method=method,relax_model="none")
            pool=[r for r in rows if r["split"]=="train" and r["alternatives"][method].get("rank_max_component")==0
                  and r["alternatives"][method].get("encodable_without_clipping")
                  and r["alternatives"][method].get("coverage")==r["n_atoms_CIF"]]
            examined=[]
            for r in sorted(pool,key=lambda r:sha(f"rank0:{method}:{r['id']}")):
                idx=r["id"]
                s=Structure.from_str(raw[idx]["cif"],fmt="cif")
                sg=m.structure2structure_graph(s)
                edges=[(u,v,tuple(int(x)-int(y) for x,y in zip(d["to_jimage"],d.get("from_jimage",(0,0,0)),strict=True)))
                       for u,v,d in sg.graph.edges(data=True)]
                txt=serialize(s,edges)
                assert not any(abs(x)>1 for _,_,t in edges for x in t)
                native=checker.check_SLICES(txt,4,dupli_check=True)
                examined.append({"cif_id":idx,"official_strict":bool(native)})
                if native:
                    panel.append((f"REAL_R0_{method}_{idx}",txt,idx,method))
                    break
            (out/f"rank0_screen_{method}.json").write_text(json.dumps({"eligible":len(pool),"review":examined},indent=2))
    return panel


def main():
    phase=sys.argv[1]
    if phase not in ("initial","rank0_extension","matched_rank0_diagnostic","mixed_component"):
        raise ValueError(phase)
    warnings.filterwarnings("ignore",category=UserWarning,module="pymatgen")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("SLICES_DEVICE")!="cpu":
        raise RuntimeError("CPU-only required")
    np.random.seed(2601121)
    panel=setup(phase)
    jobs=[]
    for ident,text,idx,source in panel:
        g=parse_text(text)
        rank=analyze(len(g.symbols),g.edges)
        jobs.append({"candidate_id":ident,"SLICES":text,"decode_eligible":True,"source":source,
                     "source_sha256":sha(text),"reference_index":idx,
                     "source_cif_sha256":sha(raw[idx]["cif"]) if idx is not None else None,
                     "input_composition":dict(__import__("collections").Counter(g.symbols)),
                     "n_tokens":len(text.split()),"rank":rank["rank_global"],"component_ranks":[c["rank"] for c in rank["components"]],
                     "official_strict":bool(checker.check_SLICES(text,4,dupli_check=True))})
    case_dir=out/phase
    case_dir.mkdir()
    (case_dir/"case_manifest.json").write_text(json.dumps(jobs,indent=2))
    if not jobs:
        return
    for path in ("structures","worker_logs"):
        (case_dir/path).mkdir()
    for var in ("SLICES_NEQUIP_MODEL_S","SLICES_NEQUIP_MODEL_L"):
        if not Path(os.environ[var]).is_file():
            raise RuntimeError(f"Need local CPU asset: {var}")
    # Explicit NequIP avoids dependency/download fallback.
    # The backend pins both previously compiled CPU assets.
    decoder.initialize(case_dir,"nequip-s+l")
    if decoder.DECODER.relax_model!="nequip-s+l":
        raise RuntimeError("CPU NequIP backend unavailable")
    match=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,attempt_supercell=False,
                           comparator=ElementComparator())
    with (case_dir/"reconstruction.jsonl").open("x",buffering=1) as f:
        for job in jobs:
            np.random.seed(int(job["source_sha256"][:8],16))
            record=decoder.reconstruct(job,case_dir)
            row={k:v for k,v in job.items() if k!="SLICES"}
            row.update(record)
            row["stage1_returned"]=row.get("stages_returned",0)>=1
            row["stage2_returned"]=row.get("stages_returned",0)>=2
            row["stage3_returned"]=row.get("stages_returned",0)>=3
            row["match"]={}
            if job["reference_index"] is not None:
                cif=raw[job["reference_index"]]["cif"]
                ref=Structure.from_str(cif,fmt="cif")
                row["reference_lattice"]={"abc_A":ref.lattice.abc,"angles_deg":ref.lattice.angles}
                for n,path in enumerate(row.get("structures",[]),1):
                    row["match"][str(n)]=bool(match.fit(ref,Structure.from_file(path)))
            f.write(json.dumps(row,allow_nan=False)+"\n")
            print(job["candidate_id"],row["decode_status"],row.get("failure"),flush=True)


if __name__=="__main__":
    main()
