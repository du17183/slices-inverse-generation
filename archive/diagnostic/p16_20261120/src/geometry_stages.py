"""Observe, without changing its decisions, the pinned CPU SLI2Cry path."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import traceback
import warnings

import numpy as np
from ase import Atoms
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import EconNN
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES
from slices import relax_backends

from periodic_graph_equivalence import equivalent
from periodic_graph_validator import Graph,graph_state,parse_text

ROOT=Path(__file__).resolve().parents[1]
DECODER=None
TOLS=(.01,.05,.10,.20)


def choose():
    old=ROOT.parent/"p15_20261120/results/p15"
    with (old/"rule_comparison_gpu/unified_metrics.csv").open() as f:
        generated=list(csv.DictReader(f))
    manifest=[]
    def rank(r):
        return hashlib.sha256(("P16-D-v1:"+r["candidate_id"]).encode()).hexdigest()
    for arm in ("M0","M1"):
        bins=defaultdict(deque)
        for r in sorted(generated,key=rank):
            if r["arm"]==arm and r["decode_status"]=="FULL_STRUCTURE_RETURNED":
                k=r["invariant_topology"]=="EQUIVALENT",r["geometric_system_match"]=="True",r["crystal_system"]
                bins[k].append(r)
        out=[]
        while len(out)<16:
            for k in sorted(bins,key=lambda x:(not x[0],not x[1],x[2])):
                if bins[k] and len(out)<16:
                    out.append(bins[k].popleft())
        manifest.extend(dict(candidate_id=r["candidate_id"],group=arm,text=r["SLICES"],target_system=r["crystal_system"],
                     historical_topology=r["invariant_topology"],historical_geometric_hit=r["geometric_system_match"]) for r in out)
    refs=json.loads((old/"checker_control_manifest.json").read_text())[:12]
    names=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
    for ref in refs:
        sg=parse_text(ref["SLICES"]).space_group
        size=[2,15,74,142,167,194,230]
        target=next((name for bound,name in zip(size,names,strict=True) if sg and sg<=bound),None)
        manifest.append(dict(candidate_id=ref["candidate_id"],group="CIF",text=ref["SLICES"],target_system=target,
                             reference_index=ref["reference_index"]))
    return manifest


def init():
    global DECODER
    directory=ROOT/"results/p16/D_snapshots/traces"/str(os.getpid())
    directory.mkdir(parents=True,exist_ok=False)
    os.chdir(directory)
    DECODER=SLICES(relax_model="auto")


def stage_graph(s,tol):
    g=StructureGraph.from_local_env_strategy(s,EconNN(tol=tol,cutoff=10.0)).graph
    edges=[]
    for i,j,val in g.edges(data=True):
        dst=val.get("to_jimage",(0,0,0))
        src=val.get("from_jimage",(0,0,0))
        edges.append((i,j,tuple(int(x-y) for x,y in zip(dst,src,strict=True))))
    return Graph([x.specie.symbol for x in s],edges)


def atom_snapshot(atoms):
    return dict(numbers=atoms.numbers.tolist(),pos=atoms.positions.tolist(),cell=atoms.cell.array.tolist(),pbc=atoms.pbc.tolist())


def observe(row):
    d=DECODER
    c={"candidate_id":row["candidate_id"],"group":row["group"],"target_system":row["target_system"]}
    r={**c,"geom":[],"sym":[],"top":[],"details":{}}
    p=ROOT/"results/p16/D_snapshots"/f'{row["candidate_id"]}.json'
    stages={}
    pre=[]
    energy=[]
    saved=[]
    pre_orig=relax_backends.preoptimize
    ase_orig=Atoms.get_potential_energy
    adaptor_desc=AseAtomsAdaptor.__dict__["get_structure"]
    adapt_orig=AseAtomsAdaptor.get_structure

    def wrap_pre(st):
        after,info=pre_orig(st)
        pre.append((after.copy(),dict(info)))
        return after,info

    def wrap_energy(atoms,*args,**kwargs):
        if atoms.calc is not d.relaxer.energy_calc:
            return ase_orig(atoms,*args,**kwargs)
        before=atom_snapshot(atoms)
        try:
            return ase_orig(atoms,*args,**kwargs)
        finally:
            energy.append(dict(before=before,after=atom_snapshot(atoms)))

    def wrap_structure(atoms,*args,**kwargs):
        s=adapt_orig(atoms,*args,**kwargs)
        saved.append(s.copy())
        return s

    try:
        raw=parse_text(row["text"])
        breaks=(2,15,74,142,167,194,230)
        labels=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
        prefix=next((name for bound,name in zip(breaks,labels,strict=True)
                     if raw.space_group and raw.space_group<=bound),None)
        r["details"].update(encoded_space_group=raw.space_group,encoded_crystal_system=prefix,
                            encoded_matches_target=prefix==row["target_system"] and prefix is not None)
        d.unstable_graph=False
        d.from_SLICES(row["text"],4,fix_duplicate_edge=True)
        relax_backends.preoptimize=wrap_pre
        Atoms.get_potential_energy=wrap_energy
        AseAtomsAdaptor.get_structure=staticmethod(wrap_structure)
        try:
            seq,e=d.to_structures()
        finally:
            relax_backends.preoptimize=pre_orig
            Atoms.get_potential_energy=ase_orig
            AseAtomsAdaptor.get_structure=adaptor_desc
        stages["S0"],stages["S1"]=seq[:2]
        if pre:
            stages["S1_preopt"]=pre[0][0]
        if saved:
            stages["S2"]=saved[-1]
        if len(seq)==3:
            stages["S3"]=seq[2]
            r["details"]["energy_EV_per_atom"]=e
        r["details"].update(energy_readout_count=len(energy),
                            oamL_arrays_exact=bool(energy) and all(x["before"]==x["after"] for x in energy),
                            preopt_record=pre[0][1] if pre else None,
                            s2_s3_exact="S2" in stages and "S3" in stages and
                            np.array_equal(stages["S2"].frac_coords,stages["S3"].frac_coords) and
                            np.array_equal(stages["S2"].lattice.matrix,stages["S3"].lattice.matrix))
        previous=None
        prior_g=None
        for key,s in stages.items():
            coords=np.asarray(s.frac_coords)
            cell=np.asarray(s.lattice.matrix)
            data={**c,"stage":key,"status":"PASS","n_sites":len(s),"a":s.lattice.a,"b":s.lattice.b,"c":s.lattice.c,
                  "alpha":s.lattice.alpha,"beta":s.lattice.beta,"gamma":s.lattice.gamma,"volume":s.volume,
                  "fractional_xyz":json.dumps(coords.tolist()),"lattice":json.dumps(cell.tolist())}
            if previous is not None:
                dif=(coords-previous.frac_coords+.5)%1-.5
                rms=np.sqrt(np.mean(np.sum((dif@cell)**2,axis=1)))
                data.update(delta_periodic_displacement_rms=float(rms),cell_frobenius_change=float(np.linalg.norm(previous.lattice.matrix-cell)))
            r["geom"].append(data)
            previous=s
            for tol in TOLS:
                rec={**c,"stage":key,"symprec_A":tol}
                try:
                    sa=SpacegroupAnalyzer(s,symprec=tol)
                    sys=sa.get_crystal_system()
                    rec.update(space_group=sa.get_space_group_number(),geometry_system=sys,
                               target_match=sys==c["target_system"],status="PASS")
                except Exception as exc:
                    rec.update(status="FAIL",error=f"{type(exc).__name__}: {exc}")
                r["sym"].append(rec)
            record={**c,"stage":key,"econ_tol":.2}
            try:
                g=stage_graph(s,.2)
                s0=graph_state(g.symbols,g.edges)
                record.update(connectivity_components=s0["components"],n_sites=len(s),
                              layer_rank=s0["periodic_rank"],n_edges=len(g.edges),mean_degree=2*len(g.edges)/len(s),
                              translation_counts=json.dumps(dict(Counter(str(v) for _,_,v in g.edges))),
                              edges=json.dumps(g.edges),equivalence_to_input=equivalent(raw,g),status="PASS")
                record["equivalence_to_previous"]=equivalent(prior_g,g) if prior_g is not None else None
                prior_g=g
                for tol in (.15,.25):
                    try:
                        record[f"fixed_geometry_equivalence_{tol}"]=equivalent(g,stage_graph(s,tol))
                    except Exception as exc:
                        record[f"fixed_geometry_equivalence_{tol}"]=f"FAIL:{type(exc).__name__}"
            except Exception as exc:
                record.update(status="FAIL",error=f"{type(exc).__name__}: {exc}")
            r["top"].append(record)
        r["complete_S0_S3"]=all(v in stages for v in ("S0","S1","S2","S3"))
    except Exception as exc:
        r["error"]=f"{type(exc).__name__}: {exc}"
        r["traceback"]=traceback.format_exc()
    with p.open("x") as f:
        json.dump({"identity":row,"structures":{k:v.as_dict() for k,v in stages.items()},
                   "OAM_L":energy,"observations":r},f,default=lambda o:o.item() if isinstance(o,np.generic) else str(o))
    return r


def dump_csv(rows,path):
    if not rows:
        raise ValueError(f"no stage records for {path}")
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("CPU-only stage")
    warnings.filterwarnings("ignore")
    out=ROOT/"results/p16"
    (out/"D_snapshots").mkdir()
    manifest=choose()
    with (out/"D_manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2)
    with ProcessPoolExecutor(max_workers=6,initializer=init) as pool,(out/"D_progress.jsonl").open("x",buffering=1) as f:
        rows=[]
        for r in pool.map(observe,manifest):
            f.write(json.dumps(r,default=lambda o:o.item() if isinstance(o,np.generic) else str(o))+"\n")
            rows.append(r)
    for key,name in (("geom","geometry_stage_metrics"),("top","topology_stage_metrics"),("sym","crystal_system_sensitivity")):
        dump_csv([x for r in rows for x in r[key]],out/f"{name}.csv")
    print("D complete",sum(r.get("complete_S0_S3",False) for r in rows),len(rows))


if __name__=="__main__":
    main()
