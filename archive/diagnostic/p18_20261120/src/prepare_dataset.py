"""Select and authenticate frozen samples, without replaying native optimization."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import traceback
import warnings

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifFile
from geometry_fit import FitBoundary, NativeFit, arrays_close
from periodic_graph_equivalence import equivalent
from periodic_graph_validator import parse_text
from slices import core
from slices.core import SLICES

from p18_common import OUT, P15, P16, P17, digest, keys, put, read_csv, store_csv, summary


def rank(key):
    return hashlib.sha256(("P18-v1:"+key).encode()).hexdigest()


def old_json(path):
    return json.loads(path.read_text())


def strict_hash(path,project,digests):
    sha=digest(path)
    if sha!=digests[str(path.relative_to(project))]:
        raise ValueError(f"Frozen input hash mismatch for {path}")
    return sha


def archive_index(project):
    return {name:sha for sha,name in (line.split(maxsplit=1) for line in (project/"FILES_SHA256SUMS").read_text().splitlines())}


def signature(g):
    degree=Counter()
    for i,j,n in keys(g):
        degree[i]+=1
        degree[j]+=1
    return tuple(sorted((name,degree[i]) for i,name in enumerate(g.symbols))),len(keys(g))


def manifest():
    p16index=archive_index(P16)
    p17index=archive_index(P17)
    p15index=archive_index(P15)
    p16=P16/"results/p16"
    p17=P17/"results/p17"
    p15=P15/"results/p15"
    strict_hash(p16/"D_manifest.json",P16,p16index)
    strict_hash(p17/"A_eval/request_outcomes.csv",P17,p17index)
    strict_hash(p17/"A_eval/decode/decode_progress.jsonl",P17,p17index)
    strict_hash(p17/"geometry_pilot_manifest.json",P17,p17index)
    strict_hash(p15/"checker_control_manifest.json",P15,p15index)
    strict_hash(p15/"checker_control_decode/decode_progress.jsonl",P15,p15index)
    overlap={r["candidate_id"] for r in old_json(p17/"geometry_pilot_manifest.json")}
    models={r["candidate_id"]:r for r in read_csv(p17/"A_eval/request_outcomes.csv") if r["arm"]=="Reserve"}
    controls=old_json(p15/"checker_control_manifest.json")
    receipts=[{z["candidate_id"]:z for z in (json.loads(line) for line in file.open())}
              for file in (p17/"A_eval/decode/decode_progress.jsonl",p15/"checker_control_decode/decode_progress.jsonl")]
    records=[]
    ancestry=defaultdict(list)
    overlap_events=[]
    texts=set()
    oldrows=old_json(p16/"D_manifest.json")
    for row in oldrows:
        verify_path=p16/"D_snapshots"/(row["candidate_id"]+".json")
        row={**row,"source":"P16_"+row["group"],"archive":str(verify_path),
             "archive_sha256":strict_hash(verify_path,P16,p16index),
             "subset":"control" if row["group"]=="CIF" else "generated",
             "p17_overlap":row["candidate_id"] in overlap}
        records.append(row)
        node=parse_text(row["text"])
        if row["subset"]=="generated":
            for old_id,old_node in ancestry[signature(node)]:
                if equivalent(old_node,node)=="EQUIVALENT":
                    overlap_events.append(dict(candidate_id=row["candidate_id"],compared=old_id,status="old_fixed_graph_equivalent"))
            ancestry[signature(node)].append((row["candidate_id"],node))
            texts.add(row["text"])
    bins=defaultdict(deque)
    raw_eligible=0
    for identity,r in sorted(models.items(),key=lambda item:rank(item[0])):
        if r["full_structure"]!="True" or r["decode_id"] not in receipts[0]:
            continue
        node=parse_text(r["SLICES"])
        raw_eligible+=1
        n=len(node.symbols)
        bins[(r["train_seed"],r["crystal_system"],n>10,len(keys(node))/n>3)].append((identity,r,node))
    added=0
    while added<68:
        work=False
        for key in sorted(bins):
            if not bins[key] or added==68:
                continue
            work=True
            identity,r,node=bins[key].popleft()
            if r["SLICES"] in texts:
                overlap_events.append(dict(candidate_id=identity,status="skipped_exact_text"))
                continue
            matches=[(prior,equivalent(old,node)) for prior,old in ancestry[signature(node)]]
            bad=[prior for prior,result in matches if result=="EQUIVALENT"]
            if bad:
                overlap_events.append(dict(candidate_id=identity,compared=bad[0],status="skipped_equivalent_periodic_graph"))
                continue
            for prior,result in matches:
                if result.startswith("INCONCLUSIVE"):
                    overlap_events.append(dict(candidate_id=identity,compared=prior,status=result))
            rec=receipts[0][r["decode_id"]]
            files=rec["structures"][:2]
            hashes=[strict_hash(Path(file),P17 if Path(file).is_relative_to(P17) else P16,
                                p17index if Path(file).is_relative_to(P17) else p16index) for file in files]
            rows={name:rec.get(name) for name in ("fit_steps","fit_converged","fit_task","relax_steps","relax_converged","timings")}
            records.append(dict(candidate_id=identity,text=r["SLICES"],target_system=r["crystal_system"],
                                source="P17_Reserve_"+r["train_seed"],subset="generated",
                                p17_overlap=False,stage_cifs=files,stage_sha256=hashes,receipt=rows,
                                train_seed=int(r["train_seed"]),sampling_seed=int(r["sampling_seed"]),
                                decoder_id=r["decode_id"]))
            ancestry[signature(node)].append((identity,node))
            texts.add(r["SLICES"])
            added+=1
        if not work:
            raise RuntimeError("frozen Reserve inputs exhausted")
    old_ids={r["candidate_id"] for r in records}
    from geometry_common import crystal_system
    for row in controls:
        cid=row["candidate_id"]
        if cid in old_ids:
            continue
        rec=receipts[1][cid]
        files=rec["structures"][:2]
        hashes=[strict_hash(Path(file),P15,p15index) for file in files]
        sg=parse_text(row["SLICES"]).space_group
        metadata={name:rec.get(name) for name in ("fit_steps","fit_converged","fit_task","relax_steps","relax_converged","timings")}
        records.append(dict(candidate_id=cid,text=row["SLICES"],source="P15_CIF",subset="control",
                            p17_overlap=False,reference_index=row["reference_index"],target_system=crystal_system(sg),
                            stage_cifs=files,stage_sha256=hashes,receipt=metadata))
    expected={r["candidate_id"] for r in controls}
    assert len(records)==120 and len({r["candidate_id"] for r in records})==120
    assert {r["candidate_id"] for r in records if r["subset"]=="control"}==expected
    control_split={}
    for i,cid in enumerate(sorted(expected,key=lambda value:rank("split:"+value))):
        control_split[cid]="train" if i<12 else "validation" if i<16 else "heldout"
    p17_metadata={r["candidate_id"]:r for r in read_csv(p17/"symmetry_fitting_ablation.csv") if r["arm"]=="G0"}
    for r in records:
        if r["subset"]=="control":
            r["calibration_split"]=control_split[r["candidate_id"]]
        saved=p17_metadata.get(r["candidate_id"])
        if saved and saved["status"]=="PASS" and saved["convergence"]:
            r["archive_native_fit_status"]={k:saved[k] for k in ("iterations","convergence","stop_reason","fit_seconds","objective_calls")}
        g=parse_text(r["text"])
        r.update(n_atoms=len(g.symbols),n_periodic_edges=len(keys(g)),encoded_sg=g.space_group)
    put(OUT/"geometry_manifest.json",records)
    put(OUT/"overlap_audit.json",dict(n_legacy_generated=32,n_reserve_pool_eligible=raw_eligible,n_reserve_reused=68,
                                     overlap_p17_pilot=sorted(overlap&{r["candidate_id"] for r in records}),
                                     periodic_graph_checks=overlap_events,control_split=control_split))
    return records


def p1_cif(path):
    blocks=list(CifFile.from_file(str(path)).data.values())
    if len(blocks)!=1:
        raise ValueError("archive is not a single CIF block")
    fields=blocks[0].data
    if fields["_symmetry_Int_Tables_number"]!="1":
        raise ValueError("archive did not preserve P1 site arrays")
    fields_cell=["length_a","length_b","length_c","angle_alpha","angle_beta","angle_gamma"]
    lattice=Lattice.from_parameters(*(float(fields["_cell_"+k]) for k in fields_cell))
    names=fields["_atom_site_type_symbol"]
    coords=np.array([[float(x) for x in fields["_atom_site_fract_"+name]] for name in "xyz"]).T
    if not all(float(q)==1. for q in fields["_atom_site_occupancy"]):
        raise ValueError("nonunit occupancy in model archive")
    return Structure(lattice,names,coords)


def same_prefit(observed,archived,exact):
    if exact:
        return arrays_close(observed,archived)
    return (tuple(observed.species)==tuple(archived.species)
            and np.allclose(observed.lattice.metric_tensor,archived.lattice.metric_tensor,atol=1e-5,rtol=0)
            and np.allclose(observed.frac_coords,archived.frac_coords,atol=2e-7,rtol=0))


def capture(row,oldS0,raw_arrays):
    decoder=SLICES(relax_model="none")
    decoder.from_SLICES(row["text"],4,fix_duplicate_edge=True)
    structures=[]
    fit={}
    base_structure,base_min=core.Structure,core.fmin_l_bfgs_b

    def structure(*args,**kwargs):
        obj=base_structure(*args,**kwargs)
        structures.append(obj)
        return obj

    def minimum(_f,x,**kwargs):
        fit.update(x=x,kwargs=kwargs)
        raise FitBoundary

    def no_relax(*args,**kwargs):
        raise FitBoundary

    try:
        core.Structure,core.fmin_l_bfgs_b=structure,minimum
        decoder.relax=decoder.relax_large_cell1=decoder.relax_large_cell2=no_relax
        try:
            decoder.to_structures()
        except FitBoundary:
            pass
    finally:
        core.Structure,core.fmin_l_bfgs_b=base_structure,base_min
    if not structures or not same_prefit(structures[0],oldS0,raw_arrays):
        raise ValueError("native fit boundary does not match archived S0")
    return structures[0],fit


def prepare(row):
    cid=row["candidate_id"]
    path=OUT/"fixed"/cid
    path.mkdir()
    try:
        if "archive" in row:
            recovered=old_json(Path(row["archive"]))["structures"]
            old,final=(Structure.from_dict(recovered[s]) for s in ("S0","S1"))
        else:
            old,final=map(lambda f:p1_cif(Path(f)),row["stage_cifs"])
        s0,fit=capture(row,old,"archive" in row)
        expected=parse_text(row["text"])
        assert [str(x) for x in s0.species]==expected.symbols==[str(x) for x in final.species]
        s0.to(filename=str(path/"S0.cif"))
        put(path/"S0.json",s0.as_dict())
        put(path/"S1_archived.json",final.as_dict())
        put(path/"native_fit.json",fit)
        put(path/"source_periodic_graph.json",{"sites":expected.symbols,"edges":expected.edges,"sg_token":expected.space_group})
        data=dict(candidate_id=cid,source=row["source"],subset=row["subset"],target_system=row["target_system"],
                  encoded_sg=row["encoded_sg"],status="PASS",native_fit=bool(fit),S0_sha=digest(path/"S0.json"),
                  S1_sha=digest(path/"S1_archived.json"),n_atoms=len(s0),n_edges=row["n_periodic_edges"],
                  s0=summary(s0,expected,row["target_system"]),native_s1=summary(final,expected,row["target_system"]))
        put(path/"baseline.json",data)
        return data
    except Exception as exc:
        result=dict(candidate_id=cid,source=row["source"],subset=row["subset"],status="FAIL",
                    error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
        put(path/"baseline.json",result)
        return result


def restore(row):
    path=OUT/"fixed"/row["candidate_id"]
    audit=old_json(path/"baseline.json")
    if audit["status"]!="PASS":
        raise ValueError(audit["error"])
    s0,ref=(Structure.from_dict(old_json(path/(name+".json"))) for name in ("S0","S1_archived"))
    if digest(path/"S0.json")!=audit["S0_sha"] or digest(path/"S1_archived.json")!=audit["S1_sha"]:
        raise ValueError("fixed geometry digest mismatch")
    captured=old_json(path/"native_fit.json")
    fit=None
    if captured:
        decoder=SLICES(relax_model="none")
        decoder.from_SLICES(row["text"],4,fix_duplicate_edge=True)
        kwargs=captured["kwargs"]
        native=kwargs["args"]
        for idx in (2,5,6,15,20):
            native[idx]=np.asarray(native[idx])
        kwargs["args"]=tuple(native)
        fit=NativeFit(decoder,decoder.func,np.asarray(captured["x"]),kwargs)
    return s0,ref,fit,audit


def main():
    warnings.filterwarnings("ignore")
    records=manifest()
    (OUT/"fixed").mkdir()
    with ProcessPoolExecutor(max_workers=10) as pool,(OUT/"geometry_prepare.jsonl").open("x",buffering=1) as file:
        for i,result in enumerate(pool.map(prepare,records),1):
            file.write(json.dumps(result,allow_nan=False)+"\n")
            print(i,result["candidate_id"],result["status"],result.get("error",""),flush=True)


if __name__=="__main__":
    main()
