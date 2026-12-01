"""Apply one fixed CPU decoder and structure-level evaluation to all saved requests."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import csv
from itertools import combinations
import json
from pathlib import Path
import os
import re
import signal
import time
import traceback

from ase.data import covalent_radii
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS
import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from slices.core import SLICES

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/"configs/development.json").read_text())
REF=json.loads((ROOT/"repositories/SLICES-v4.0.2/MatterGPT/2_decode/workflow/chemPotMP.json").read_text())
DECODER=None
OUT=None
RELAX=[]
ELEMENTS={str(e) for e in Element}


def init(path):
    global DECODER, OUT
    torch.set_num_threads(1)
    OUT=Path(path)
    work=OUT/"scratch"/str(os.getpid())
    work.mkdir(parents=True)
    os.chdir(work)
    DECODER=SLICES(graph_method="econnn",relax_model="nequip-s+l")
    original=BFGS.run
    def watch(*a,**kw):
        v=original(*a,**kw)
        RELAX.append(bool(v))
        return v
    BFGS.run=watch


def expired(*args):
    raise TimeoutError("Native CPU reconstruction exceeded per-request limit")


def syntax(line):
    terms=line.split(" ")
    first=next((i for i,t in enumerate(terms) if t in ELEMENTS),None)
    edge=next((i for i,t in enumerate(terms) if t.isascii() and t.isdecimal()),None)
    if first is None or edge is None or first>=edge or (len(terms)-edge)%3!=0:
        return False
    if not all(t in ELEMENTS for t in terms[first:edge]):
        return False
    return all(a.isascii() and a.isdecimal() and b.isascii() and b.isdecimal() and re.fullmatch(r"[+o-]{3}",c)
               for a,b,c in zip(terms[edge::3],terms[edge+1::3],terms[edge+2::3]))


def calculate(row):
    i=row["candidate_id"]
    started=time.monotonic()
    rec=dict(**row,syntax_valid=syntax(row["slices"]),parse_ok=False,native_graph_ok=False,
             full_reconstruction=False,reasonable=False,relax_converged=None,status="SYNTAX_FAIL",wall_s=None)
    with (OUT/"worker_logs"/f"{i:04d}.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
        stage="parser"
        try:
            if rec["syntax_valid"]:
                DECODER.from_SLICES(row["slices"],strategy=4,fix_duplicate_edge=True)
                rec["parse_ok"]=True
                rec["native_graph_ok"]=bool(DECODER.check_SLICES(row["slices"],strategy=4,dupli_check=False))
                if not rec["native_graph_ok"]:
                    rec["status"]="NATIVE_GRAPH_REJECTED"
                elif row["decode_this"]:
                    stage="reconstruction"
                    old=signal.signal(signal.SIGALRM,expired)
                    signal.setitimer(signal.ITIMER_REAL,CONFIG["reconstruction"]["wall_timeout_s"])
                    try:
                        RELAX.clear()
                        DECODER.unstable_graph=False
                        DECODER.from_SLICES(row["slices"],strategy=4,fix_duplicate_edge=True)
                        expected=Counter(DECODER.atom_symbols)
                        stages,energy=DECODER.to_structures()
                    finally:
                        signal.setitimer(signal.ITIMER_REAL,0)
                        signal.signal(signal.SIGALRM,old)
                    rec["relax_converged"]=RELAX[-1] if RELAX else None
                    rec["stages"]=len(stages)
                    if len(stages)<3:
                        rec["status"]="NO_REFINED_ENDPOINT"
                    else:
                        st=stages[-1]
                        xyz=st.frac_coords
                        a=AseAtomsAdaptor.get_atoms(st)
                        radii=covalent_radii[a.numbers]
                        cut=float(np.min(a.cell.lengths())+1e-4)
                        cut=max(cut,2.4*max(radii))
                        ii,jj,ds=neighbor_list("ijd",a,cut,self_interaction=False)
                        if ds.size==0:
                            raise ValueError("Periodic distances unavailable")
                        close=bool((ds<.52*(radii[ii]+radii[jj])).any())
                        comp=st.composition.get_el_amt_dict()
                        cond=float(np.linalg.cond(st.lattice.matrix))
                        plausible=bool(np.isfinite(xyz).all() and 2<=st.volume/len(st)<=150 and
                                       cond<=30 and not close and Counter(st.species[i].symbol for i in range(len(st)))==expected)
                        rec.update(status="FULL_ENDPOINT",full_reconstruction=True,reasonable=plausible,
                                   minimum_periodic_distance_A=float(ds.min()),volume_per_atom_A3=st.volume/len(st),
                                   lattice_condition=cond,composition=st.composition.reduced_formula,
                                   elements=sorted(comp),collision=close,energy_per_atom_eV=float(energy),
                                   structure_json=f"structures/{i:04d}.json")
                        st.to(filename=str(OUT/"structures"/f"{i:04d}.cif"))
                        (OUT/rec["structure_json"]).write_text(json.dumps(st.as_dict()))
                        if set(comp)<=set(REF) and np.isfinite(energy):
                            rec["eform_proxy"]=float(energy)-sum(comp[x]*REF[x] for x in comp)/sum(comp.values())
                else:
                    rec["status"]="SMOKE_NOT_SCHEDULED_FOR_3D"
        except Exception as exc:
            rec.update(status=f"{stage.upper()}_FAIL",error=repr(exc),traceback=traceback.format_exc())
    rec["wall_s"]=time.monotonic()-started
    return rec


def aggregate(rows,folder,total_s):
    mappings=list(csv.DictReader((ROOT/"data/metadata/structure_groups.csv").open()))
    inputs=json.loads((ROOT/"data/raw/cifs_filtered.json").read_text())
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    train=defaultdict(list)
    unique=defaultdict(list)
    for p in mappings:
        if p["split"]=="train":
            s=Structure.from_str(inputs[int(p["source_cif_index"])]["cif"],fmt="cif")
            train[s.composition.reduced_formula].append(s)
    novel=0
    valid=[]
    for r in rows:
        if not r["reasonable"]:
            continue
        s=Structure.from_dict(json.loads((folder/r["structure_json"]).read_text()))
        key=s.composition.reduced_formula
        r["unique_structure"]=not any(matcher.fit(s,t) for t in unique[key])
        r["novel_to_training"]=not any(matcher.fit(s,t) for t in train[key])
        if r["unique_structure"]:
            unique[key].append(s)
            novel+=r["novel_to_training"]
        valid.append(r)
    diversity=[]
    for a,b in combinations(valid,2):
        u,v=set(a["elements"]),set(b["elements"])
        diversity.append(1.-len(u&v)/len(u|v))
    return dict(requests=len(rows),eos=sum(r["first_eos"] is not None for r in rows),
                valid_pad_envelopes=sum(r["valid_envelope"] for r in rows),
                syntax=sum(r["syntax_valid"] for r in rows),parse=sum(r["parse_ok"] for r in rows),
                native_graph=sum(r["native_graph_ok"] for r in rows),decode_scheduled=sum(r["decode_this"] for r in rows),
                reconstruct=sum(r["full_reconstruction"] for r in rows),reasonable=len(valid),
                confirmed_relax=sum(r["relax_converged"] is True for r in rows),
                unique=sum(map(len,unique.values())),novel_unique=novel,element_set_Jaccard_distance=np.mean(diversity).item() if diversity else None,
                failure_status=dict(Counter(r["status"] for r in rows)),decode_wall_s=total_s,
                valid_per_min=len(valid)*60/total_s)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--samples",default="samples.jsonl")
    a=parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    folder=(a.run/"evaluation").resolve()
    folder.mkdir()
    for n in ("scratch","worker_logs","structures"):
        (folder/n).mkdir()
    inp=[json.loads(l) for l in (a.run/a.samples).read_text().splitlines()]
    smoke=json.loads((a.run/"config.yaml").read_text())["smoke"]
    n=min(len(inp),CONFIG["reconstruction"]["smoke_attempts"]) if smoke else len(inp)
    for r in inp:
        r["decode_this"]=r["candidate_id"]<n
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(folder,)) as ex:
        with (folder/"raw_reconstruction.jsonl").open("x",buffering=1) as f:
            rows=[]
            for result in ex.map(calculate,inp):
                rows.append(result)
                f.write(json.dumps(result,allow_nan=False)+"\n")
    total=time.monotonic()-t
    report=aggregate(rows,folder,total)
    (folder/"outcomes.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    (folder/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report,flush=True)
    if smoke and not (report["requests"]>=100 and report["eos"] and report["parse"] and report["reasonable"]):
        raise RuntimeError("C/D pipeline smoke failed")


if __name__=="__main__":
    main()
