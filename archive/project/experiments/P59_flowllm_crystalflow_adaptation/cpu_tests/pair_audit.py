"""Audit a frozen train/validation SLICES→reference geometry cohort on CPU."""
import argparse
import csv
import hashlib
import json
import os
import random
import signal
import socket
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from geometry_flow import lifted_path
from periodic_pair import (align_ref, edge_array, enumerate_witnesses, extract_from_decoder,
                           extract_from_geometry, int_det, vectors, witness_for, wrap_voltage)

H=Path(__file__).resolve().parents[1]
ROOT=H.parents[1]
P26=ROOT/"experiments/P26_dataset_reconstruction"
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
BINS=((1,6),(7,12),(13,20))
ELEMENTS={e.symbol for e in Element}
SPLITS={"train":2,"val":1}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(p, content):
    (H/p).write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def nodes(line):
    tokens=line.split()
    start=next(i for i,t in enumerate(tokens) if t in ELEMENTS)
    end=next(i for i,t in enumerate(tokens) if t.isascii() and t.isdecimal())
    assert all(t in ELEMENTS for t in tokens[start:end]) and end>start
    return end-start


def source_data():
    source=P26/"reports/P26_dataset_A_manifest.csv"
    status=P26/"data/p26_legacy_training_screen.csv"
    with (P26/"SHA256SUMS").open() as f:
        expected={line.split()[1].removeprefix("./"):line.split()[0] for line in f if len(line.split())==2}
    for p in (source,status):
        assert digest(p.read_bytes())==expected[str(p.relative_to(P26))]
    data=read_csv(source)
    admission={r["Group_ID"]:r["Status"] for r in read_csv(status)}
    infos={"data":str(source.relative_to(ROOT)),"data_sha256":digest(source.read_bytes()),
           "eligible_train_path":str(status.relative_to(ROOT)),"eligible_train_sha256":digest(status.read_bytes())}
    seen=set()
    source_ids={}
    token_hashes={}
    cif_hashes={}
    for row in data:
        g=row["Group_ID"]
        assert g not in seen
        seen.add(g)
        assert digest(row["CIF"].encode())==row["CIF_SHA256"]
        row["node_count"]=nodes(row["SLICES"])
        row["rank_hash"]=digest(("P59-frozen-pair-v1:"+g).encode())
        row["rng_seed"]=int(row["rank_hash"][:8],16)
        if row["Split"] not in {*SPLITS,"test"}:
            raise ValueError("Unexpected split")
        token=digest(row["SLICES"].encode())
        for lookup,key in ((source_ids,row["Source_Material_IDs"]),(token_hashes,token),(cif_hashes,row["CIF_SHA256"])):
            lookup.setdefault(key,set()).add(row["Split"])
    assert len(seen)==2379 and Counter(r["Split"] for r in data)=={"train":1903,"val":238,"test":238}
    covers=Counter((r["Split"],r["Crystal_System"],r["node_count"]) for r in data)
    infos.update(population=len(data),split_counts=Counter(r["Split"] for r in data),
        unique_source_IDs=len(source_ids),cif_sha_verified=len(data),SLICES_count=len(data),
        strict_method=sum(r["Eligible_Method_Strict"].lower()=="true" for r in data),
        engineering_admitted_train=sum(admission.get(r["Group_ID"])=="ALLOW_ENGINEERING_PILOT_ONLY" for r in data),
        test_geometry_read=False,
        cross_split_source_id=sum(len(v)>1 for v in source_ids.values()),
        cross_split_exact_cif=sum(len(v)>1 for v in cif_hashes.values()),
        cross_split_exact_slices=sum(len(v)>1 for v in token_hashes.values()),
        strata=[[s,g,n,c] for (s,g,n),c in sorted(covers.items())])
    picked=[]
    for split,n in SPLITS.items():
        for system in SYSTEMS:
            for lower,upper in BINS:
                ready=[r for r in data if r["Split"]==split and r["Crystal_System"]==system and
                       lower<=r["node_count"]<=upper and (split!="train" or
                       admission.get(r["Group_ID"])=="ALLOW_ENGINEERING_PILOT_ONLY")]
                picked.extend(sorted(ready,key=lambda r:r["rank_hash"])[:n])
    assert len({r["Group_ID"] for r in picked})==len(picked)<=63
    b0=set()
    for system in SYSTEMS:
        choices=[r for r in picked if r["Crystal_System"]==system and r["Split"]=="train"]
        if choices:
            b0.add(min(choices,key=lambda r:r["rank_hash"])["Group_ID"])
    infos["stage3_design_ids"]=sorted(b0)
    infos["selection"]=[{k:r[k] for k in ("Group_ID","Source_Material_IDs","CIF_SHA256","SLICES","Composition",
                   "Split","Crystal_System","node_count","rank_hash","rng_seed")} for r in picked]
    return picked,infos


def expired(signum,frame):
    raise TimeoutError("P59 fixed per-request CPU timeout")


def write_geometry(path,obj,exact_reader=False):
    path.write_text(json.dumps(obj.as_dict())+"\n")
    obj.to(filename=str(path.with_suffix(".cif")),fmt="cif")
    if exact_reader:
        from pymatgen.io.cif import CifParser
        loaded=CifParser(str(path.with_suffix(".cif")),frac_tolerance=0).parse_structures(primitive=False)[0]
    else:
        loaded=Structure.from_file(str(path.with_suffix(".cif")),primitive=False)
    assert Counter(x.specie.symbol for x in loaded)==Counter(x.specie.symbol for x in obj)
    assert np.allclose(loaded.lattice.parameters,obj.lattice.parameters,atol=1e-5,rtol=0)
    assert [x.specie.symbol for x in loaded]==[x.specie.symbol for x in obj]
    err=(loaded.frac_coords-obj.frac_coords+.5)%1-.5
    assert np.max(np.abs(err))<1e-7


def matcher():
    return StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)


def symmetry_receipt(obj):
    result=SpacegroupAnalyzer(obj).get_symmetry_dataset()
    if result is None:
        return None
    eq=result.equivalent_atoms
    return dict(spacegroup=int(result.number),symmetry_orbit_sizes=sorted(Counter(eq).values(),reverse=True))


def diagnostics(st):
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    from pymatgen.io.ase import AseAtomsAdaptor
    a=AseAtomsAdaptor.get_atoms(st)
    rad=covalent_radii[a.numbers]
    cutoff=max(float(np.min(a.cell.lengths())+1e-4),float(2.4*max(rad)))
    i,j,d=neighbor_list("ijd",a,cutoff,self_interaction=False)
    if not len(d):
        raise ValueError("No periodic pairs available")
    volume=st.volume/len(st)
    condition=float(np.linalg.cond(st.lattice.matrix))
    collision=bool(np.any(d < .52*(rad[i]+rad[j])))
    return dict(volume_per_atom=volume,min_distance=float(min(d)),cell_cond=condition,collision=collision,
                positive_volume=bool(np.linalg.det(st.lattice.matrix)>0),
                reasonable=bool(np.isfinite(st.frac_coords).all() and 2<=volume<=150 and condition<=30 and not collision))


def finish_status(q, initial_cert, matches):
    if not matches or matches[0] is None:
        return "REF_WITNESS_MISSING"
    elif q["atom_mapping_complete"] is not True:
        return "REF_MAPPING_NOT_CERTIFIED"
    elif initial_cert is None:
        return "STAGE2_TOPOLOGY_CHANGED"
    elif not q["stage2_geometry"]["reasonable"]:
        return "STAGE2_GEOMETRY_ILLEGAL"
    return "STRICT_PAIR"


def pair(row, exact_reader=False):
    from slices.core import SLICES
    group=row["Group_ID"]
    parent=H/"geometry_pairs" if not exact_reader else H/"geometry_pairs/recovery_readout_v2"
    pairdir=parent/group
    pairdir.mkdir(exist_ok=False)
    work=pairdir/"scratch"
    work.mkdir()
    os.chdir(work)
    random.seed(row["rng_seed"]);np.random.seed(row["rng_seed"])
    started=time.monotonic()
    q={k:row[k] for k in ("Group_ID","Source_Material_IDs","CIF_SHA256","Composition","Split","Crystal_System","node_count")}
    q.update(stage2_ok=False,stage3_ok=None,atom_mapping_complete=False,strict_pair=False,state="NOT_STARTED")
    state="REFERENCE"
    with (pairdir/"run.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            d=SLICES(graph_method="econnn",relax_model="none")
            ref=Structure.from_str(row["CIF"],fmt="cif",primitive=False)
            (pairdir/"reference_frozen.cif").write_text(row["CIF"])
            q["source_geometry_atoms"]=len(ref)
            graph=extract_from_decoder(d,row["SLICES"])
            (pairdir/"graph.json").write_text(json.dumps(dict(symbols=graph.symbols,edges=edge_array(graph)))+"\n")
            q["input_nodes"]=len(graph.symbols);q["input_edges"]=len(graph.edges)
            q["raw_count_and_species_match"]=sorted(graph.symbols)==sorted(x.specie.symbol for x in ref)
            q["reference_symmetry"]=symmetry_receipt(ref)
            refg=extract_from_geometry(d,ref)
            certs=enumerate_witnesses(graph,refg)
            q.update(reference_graph_state=certs.state,reference_map_count=len(certs.maps),positive_basis_map_count=certs.proper_count,
                     reference_node_permutation_count=len({a[0] for a in certs.maps if int_det(a[1])==1}),
                     reference_all_node_permutation_count=len({a[0] for a in certs.maps}),
                     reference_candidate_basis_tests=certs.basis_attempts, reference_skeleton_maps=certs.skeleton_maps)
            q["atom_mapping_complete"]=bool(q["raw_count_and_species_match"] and certs.state=="COMPLETE" and certs.proper_count)
            (pairdir/"reference_witnesses.json").write_text(json.dumps(dict(state=certs.state,maps=certs.maps, proper_count=certs.proper_count))+"\n")
            state="STAGE2"
            d.from_SLICES(row["SLICES"],strategy=4,fix_duplicate_edge=True)
            # Observe the native pre-MLIP structure passed to Stage 3. Return a
            # local sentinel copy with no MLIP; the capture, not the last list
            # entry, is the authoritative Stage-2 object.
            captured=[]
            def before_relax(st):
                captured.append(st.copy())
                return st,float("nan")
            d.relax=d.relax_large_cell1=d.relax_large_cell2=before_relax
            signal.signal(signal.SIGALRM,expired)
            signal.setitimer(signal.ITIMER_REAL,90)
            t2=time.monotonic()
            try:
                stages,_=d.to_structures()
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
            if len(captured)!=1 or len(stages)!=3 or not np.array_equal(stages[1].frac_coords,captured[0].frac_coords):
                raise ValueError("Stage2 boundary not verified")
            initial=captured[0]
            write_geometry(pairdir/"stage2.json",initial,exact_reader=exact_reader)
            write_geometry(pairdir/"stage1.json",stages[0],exact_reader=exact_reader)
            q["stage2_s"]=time.monotonic()-t2
            q["stage2_ok"]=True
            q["stage2_order_certified"]=list(graph.symbols)==[x.specie.symbol for x in initial]
            q["stage2_geometry"]=diagnostics(initial)
            gm=matcher()
            q["stage2_structural_match"]=bool(gm.fit(initial,ref) and gm.fit(ref,initial))
            state="INITIAL_TOPOLOGY"
            extracted=extract_from_geometry(d,initial)
            initcert=witness_for(graph,extracted,range(len(graph.symbols)),np.eye(3,dtype=int)) if q["stage2_order_certified"] else None
            q["stage2_edges"]=len(extracted.edges)
            q["stage2_periodic_edge_jaccard_raw"]=len(set(graph.edges)&set(extracted.edges))/len(set(graph.edges)|set(extracted.edges))
            q["initial_topology_fixed_basis"]=initcert is not None
            (pairdir/"stage2_reextracted_graph.json").write_text(json.dumps(dict(symbols=extracted.symbols,edges=edge_array(extracted),
                                           identity_basis_witness=initcert))+"\n")
            q["state"]=finish_status(q,initcert,certs.maps)
            if q["state"]=="STRICT_PAIR":
                state="PAIR_ALIGN"
                a0,f0=align_ref(initial.lattice.matrix,initial.frac_coords,initcert)
                a1,f1=align_ref(ref.lattice.matrix,ref.frac_coords,certs.maps[0])
                # Positive Euclidean cell and an exact edge witness matter at both ends.
                if min(np.linalg.det(a0),np.linalg.det(a1))<=0:
                    raise ValueError("Nonpositive certified endpoint cell determinant")
                d0=vectors(f0,a0,graph)
                d1=vectors(f1,a1,graph)
                q["lattice_pair_ok"]=True
                q["maximum_mapped_edge_length_delta"]=float(abs(np.linalg.norm(d0,axis=1)-np.linalg.norm(d1,axis=1)).max())
                geom_transform=dict(A0=a0.tolist(),A1=a1.tolist(),F0=f0.tolist(),F1=f1.tolist(),
                                    ref_certificate=certs.maps[0], source_certificate=initcert)
                (pairdir/"pair_transform.json").write_text(json.dumps(geom_transform,indent=2)+"\n")
                path=[]
                for t in (0.,.25,.5,.75,1.):
                    a,fx,dg,v=lifted_path(a0,a1,f0,f1,t)
                    fw,gw,wrap=wrap_voltage(fx,graph)
                    st=Structure(a,graph.symbols,fw)
                    calc=extract_from_geometry(d,st)
                    w=witness_for(gw,calc,range(len(graph.symbols)),np.eye(3,dtype=int))
                    path.append(dict(t=t,periodic_topology_exact=w is not None,
                                     determinant=float(np.linalg.det(a)),wrapped=wrap.tolist(),diagnostic=diagnostics(st)))
                q["path_reextracted_graph_at_all_five"]=all(v["periodic_topology_exact"] for v in path)
                q["coordinates_pair_ok"]=True
                q["strict_pair"]=True
                (pairdir/"five_point_path.json").write_text(json.dumps(path,indent=2)+"\n")
            else:
                q["lattice_pair_ok"]=q["coordinates_pair_ok"]=False
        except Exception as e:
            q.update(state=f"{state}_FAIL",error=f"{type(e).__name__}: {e}",traceback=traceback.format_exc())
    q["total_s"]=time.monotonic()-started
    return q


def run_stage3(group):
    from slices.core import SLICES
    pairdir=H/"geometry_pairs"/group
    work=pairdir/"stage3_scratch"
    work.mkdir()
    os.chdir(work)
    q=dict(Group_ID=group,stage3_ok=False)
    with (pairdir/"stage3.log").open("w") as log, redirect_stdout(log),redirect_stderr(log):
        t=time.monotonic()
        try:
            from ase.optimize import BFGS
            bfgs= BFGS.run
            converged=[]
            def observed(instance,*a,**kw):
                ok=bfgs(instance,*a,**kw)
                converged.append(bool(ok))
                return ok
            BFGS.run=observed
            # Avoid the decorator's unrelated outer alarm resetting our deadline.
            d=SLICES(graph_method="econnn",relax_model="nequip-s+l")
            stage2=Structure.from_dict(json.loads((pairdir/"stage2.json").read_text()))
            signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,120)
            try:
                out,energy=type(d).relax.__wrapped__(d,stage2)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
            write_geometry(pairdir/"stage3.json",out)
            gm=matcher()
            ref=Structure.from_file(str(pairdir/"reference_frozen.cif"))
            initial=extract_from_geometry(d,stage2)
            g=extract_from_geometry(d,out)
            same=witness_for(initial,g,range(len(stage2)),np.eye(3,dtype=int)) if len(stage2)==len(out) else None
            q.update(stage3_ok=True,bfgs_converged=converged[-1] if converged else None,
                     energy_per_atom_eV=energy,geometry=diagnostics(out), stage3_edges=len(g.edges),
                     preserved_stage2_graph=bool(same),structural_match=bool(gm.fit(ref,out) and gm.fit(out,ref)))
        except Exception as e:
            q.update(error=f"{type(e).__name__}: {e}",traceback=traceback.format_exc())
        q["seconds"]=time.monotonic()-t
    return q


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("prepare","stage2","stage3","readout-recovery"))
    args=ap.parse_args()
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    rows,source=source_data()
    audit=H/"data_audit"
    if args.mode=="prepare":
        dump("data_audit/cohort.json",source)
        print("Frozen cohort",len(rows),source["split_counts"],source["stage3_design_ids"],flush=True)
        return
    assert json.loads((audit/"cohort.json").read_text())==json.loads(json.dumps(source))
    start=time.monotonic()
    if args.mode=="stage2":
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
            q=[]
            for result in pool.map(pair,rows):
                q.append(result)
                print(result["Group_ID"],result["state"],round(result["total_s"],2),flush=True)
        dump("data_audit/stage2_results.json",q)
        print("Stage2 stage",dict(Counter(o["state"] for o in q)),time.monotonic()-start,flush=True)
    elif args.mode=="readout-recovery":
        from functools import partial
        original=json.loads((audit/"stage2_results.json").read_text())
        failures={r["Group_ID"] for r in original if "write_geometry" in r.get("traceback","")}
        assert failures=={"cif_0433","cif_1389"}
        (H/"geometry_pairs/recovery_readout_v2").mkdir(exist_ok=False)
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context("spawn")) as pool:
            updates={r["Group_ID"]:r for r in pool.map(partial(pair,exact_reader=True),[r for r in rows if r["Group_ID"] in failures])}
        dump("data_audit/stage2_readout_recovery_v2.json",updates)
        dump("data_audit/stage2_results_v2.json",[updates.get(r["Group_ID"],r) for r in original])
        print([(g,r["state"]) for g,r in updates.items()],flush=True)
    else:
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context("spawn")) as pool:
            results=[]
            for result in pool.map(run_stage3,source["stage3_design_ids"]):
                results.append(result)
                print(result["Group_ID"],result["stage3_ok"],round(result["seconds"],2),flush=True)
        dump("data_audit/stage3_results.json",results)


if __name__=="__main__":
    main()
