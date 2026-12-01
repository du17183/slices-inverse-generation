"""Isolate extraction, preprocessing, serialization and reconstructed geometry."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import traceback
import warnings

import networkx as nx
import numpy as np
from pymatgen.core import Structure
from pymatgen.util.coord import lattice_points_in_supercell
from scipy.optimize import linear_sum_assignment
from slices.core import SLICES

from p20_common import OLD,OUT,P18,actual_encoder,direct_graph,gkeys,jdump,old_orbits,read,rows,save,sha,store
from periodic_graph_validator import Graph,edge_key,graph_state,parse_text
from periodic_relation import IDENTITY,check_witness,relation
from perturb_assets import aligned_graph,structure

ENCODER=None
PARAMS="EconNN(tol=.20, cutoff=10 Å, cation_anion=False, use_fictive_radius=False)"


def init():
    global ENCODER
    warnings.filterwarnings("ignore")
    ENCODER=SLICES(graph_method="econnn",relax_model="none")


def graph_record(g):
    keys=gkeys(g)
    v=graph_state(g.symbols,sorted(keys))
    d=dict(n_nodes=len(g.symbols),n_edges=len(keys),periodic_rank=v["periodic_rank"],components=v["components"],
           lattice_index=v["lattice_index"],multiedge_nodepairs=sum(n>1 for n in Counter((i,j) for i,j,z in keys).values()),
           voltage_outside_token_range=sum(max(map(abs,q),default=0)>1 for _,_,q in keys))
    return d


def compare(ref,alt,aligned=False):
    w=None
    result={"recovered_edges":len(gkeys(alt)), "input_edges":len(gkeys(ref))}
    supported= len(ref.symbols)==len(alt.symbols)
    if supported:
        state,w=relation(ref,alt,budget=3500,seconds=1.)
    else:
        state="UNSUPPORTED_DIFFERENT_CELL_SIZE"
    result.update(graph_relation=state,matched=None,recall=None,precision=None,mapping_basis=None)
    if w:
        n=len(gkeys(ref))
        result.update(matched=n,recall=1.,precision=1.,mapping_basis="COMPLETE_EQUIVALENCE_WITNESS",witness=w)
    elif aligned and ref.symbols==alt.symbols:
        left,right=gkeys(ref),gkeys(alt)
        m=len(left&right)
        result.update(matched=m,recall=m/len(left) if left else None,precision=m/len(right) if right else None,
                      mapping_basis="FIXED_INDEX_AND_GAUGE")
    return result


def one(row):
    cid=row["unit"]
    label={k:row[k] for k in ("unit","candidate_id","cluster","subset","stage","source","target_system","target_mapping")}
    raw_target=parse_text(row["text"])
    target=aligned_graph(row)
    try:
        s=structure(row)
        work,native,serial,text,error=actual_encoder(s,ENCODER)
        direct=direct_graph(work)
        fixed=direct if work is s else direct_graph(s)
        graphs={"native_pre_storage":native,"native_serialized":serial,"EconNN_same_working_cell":direct,
                "EconNN_fixed_archive_cell":fixed}
        stages={"original":("G0","G1"),"S0":("G2","G3"),"S1":("G4_serial","G4"),"S2":("G5_serial","G5")}
        native_name,direct_name=stages[row["stage"]]
        metadata={**label,"status":"PASS","raw_stage_sites":len(s),"encoder_used_sites":len(work),
                  "encoder_changed_cell":work is not s,"extractor":PARAMS,"algorithm_edges_equal":gkeys(native)==gkeys(direct),
                  "native_parse_error":error,"target_graph_status":row["target_mapping"],
                  "pre_serial_outside":graph_record(native)["voltage_outside_token_range"],
                  "n_edges_collapsed_on_storage":len(gkeys(native))-len(gkeys(serial)) if serial else None,
                  "label_loss":len(gkeys(native)-gkeys(serial)) if serial else None}
        entry=[]
        for name,g in graphs.items():
            v=dict(**label,role=name,
                G=native_name if name=="native_serialized" else direct_name if name=="EconNN_same_working_cell" else name,
                parameters=PARAMS)
            if g:
                v.update(status="PASS",**graph_record(g))
            else:
                v.update(status="SERIALIZATION_FAILED",error=error)
            entry.append(v)
        comparisons=[]
        for mode,a,b,align in (
            ("ALGORITHM_SAME_CELL",native,direct,True),
            ("STRATEGY4_EFFECT",native,serial,True),
            ("SOURCE_TO_FIXED_STAGE",target,fixed,row["stage"]!="S2"),
            ("SOURCE_TO_SERIALIZED_STAGE",target,serial,work is s and row["stage"]!="S2"),
        ):
            if b is None:
                comparisons.append(dict(**label,comparison=mode,graph_relation="NO_SERIALIZED_GRAPH"))
                continue
            result=compare(a,b,align)
            comparisons.append(dict(**label,comparison=mode,**{k:v for k,v in result.items() if k!="witness"}))
            if "witness" in result:
                comparisons[-1]["certificate"]=jdump(result["witness"])
        evidence=dict(**metadata,graphs={k:dict(symbols=g.symbols,edges=sorted(gkeys(g))) for k,g in graphs.items() if g is not None},
            source_raw=dict(symbols=raw_target.symbols,edges=sorted(gkeys(raw_target))),
            source_gauge=dict(symbols=target.symbols,edges=sorted(gkeys(target))),
            source_voltage_certificate=row.get("source_graph_gauge"),work_cell=work.as_dict() if work is not s else None,
            native_serialized_text=text,asset=row["asset"],sha256=row["structure_sha"])
        return metadata,entry,comparisons,evidence
    except Exception as e:
        err=f"{type(e).__name__}: {e}"
        metadata=dict(**label,status="FAIL",error=err)
        return metadata,[dict(**label,role="ALL",status="FAIL",error=err)],[
            dict(**label,comparison="ALL",graph_relation="UNAVAILABLE",error=err)
        ],dict(**metadata,traceback=traceback.format_exc(),asset=row["asset"])


def exact_lift(structure,g,H):
    inverse=np.linalg.inv(H)
    shifts=np.rint(lattice_points_in_supercell(H)@H).astype(int)
    mult=len(shifts)
    coords=np.array([(r+x)@inverse for x in structure.frac_coords for r in shifts])
    species=[el for el in g.symbols for _ in shifts]
    expected=set()
    for i,j,n in gkeys(g):
        for k,offset in enumerate(shifts):
            x=(offset+np.asarray(n)-shifts)@inverse
            integers=np.flatnonzero(np.max(np.abs(x-np.rint(x)),axis=1)<1e-9)
            if len(integers)!=1:
                raise ValueError("ambiguous coset decomposition")
            dest=int(integers[0])
            expected.add(edge_key(i*mult+k,j*mult+dest,tuple(map(int,np.rint(x[dest])))))
    return Structure(EMAIL_REDACTED,species,coords),Graph(species,sorted(expected))


def lift_control():
    from orbit_dataset import ds_record
    evidence=[]
    source=next(row for row in old_orbits() if row["structure_id"]=="CIF-0002")
    s=Structure.from_dict(source["encoding_cell"])
    sym=source["encoding_symmetry"]
    _,std,_=ds_record(s)
    plain=direct_graph(s)
    H=np.rint(np.linalg.inv(sym["transformation_matrix"]).T).astype(int)
    origin=np.asarray(sym["origin_shift"])
    for label,B in (("known_supercell",np.diag([2,1,1])),("actual_standard_conventional",H)):
        lift,expected=exact_lift(s,plain,B)
        measured=direct_graph(lift)
        entry=dict(test=label,primitive_id=source["structure_id"],integer_basis=B,
                   det=int(round(np.linalg.det(B))),lift_nodes=len(lift),n_edges=len(gkeys(expected)),
                   lift_prediction=compare(expected,measured,True),conventional_map_status="NOT_APPLICABLE")
        if label=="actual_standard_conventional":
            if len(std)==len(lift) and np.allclose(std.lattice.metric_tensor,lift.lattice.metric_tensor,atol=.02,rtol=0):
                xf=lift.frac_coords+origin
                distances=std.lattice.get_all_distances(xf,std.frac_coords)
                names=np.array([str(x) for x in lift.species])
                end=np.array([str(x) for x in std.species])
                distances[names[:,None]!=end[None,:]]=1e9
                i,j=linear_sum_assignment(distances)
                move=np.rint(std.frac_coords[j]-xf).astype(int)
                m=float(distances[i,j].max())
                actual=direct_graph(std)
                witness=check_witness(expected,actual,j.tolist(),IDENTITY,(-move).tolist())
                entry.update(conventional_map_status="PROVEN" if m<=.02 and witness else "INCONCLUSIVE",
                             mapping=list(map(int,j)),origin_shift=origin,site_image_gauge=(-move).tolist(),max_A=m,
                             expected_edges=sorted(gkeys(expected)),actual_edges=sorted(gkeys(actual)))
            else:
                entry.update(conventional_map_status="INCONCLUSIVE",reason="metric or size changed under standardization")
        evidence.append(entry)
    return evidence


def explain_AUROC():
    observed=defaultdict(list)
    path=OLD/"edge_perturbation.csv"
    import csv
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["stage"] not in ("S0","S1","original") or r["scale_A"]!="0.01" or r["perturbation"]!="iid" or not r["target"]:
                continue
            c=(r["subset"],r["stage"],r["cluster"],r["unit"],r["target"]=="True")
            observed[c].append((float(r["p_joint"]),float(r["raw_distance_A"]),float(r["locally_scaled_distance"])))
    from analyze_perturbation import estimate
    group=defaultdict(list)
    stage=[]
    for (subset,unitstage,cluster,unit,y),values in observed.items():
        n=np.array(values)
        m={k:float(v) for k,v in zip(("p","d","r","high"),[*n.mean(axis=0),np.mean(n[:,0]>=.5)],strict=True)}
        stage.append(dict(subset=subset,stage=unitstage,cluster=cluster,unit=unit,target=y,n=len(n),**m))
        group[subset,unitstage,y].append((cluster,m))
    store(OUT/"S0_label_distance_diagnostics.csv",stage)
    return {"|".join(map(str,key)):{k:estimate([(cl,v[k]) for cl,v in val]) for k in ("p","d","r","high")} for key,val in group.items()}


def target_matrix_audit(rows_select):
    chosen={r["candidate_id"]:r for r in rows_select if r["stage"]=="S0"}
    passed=[]
    for cid,r in sorted(chosen.items()):
        capture=P18/"results/p18/fixed"/cid/"native_fit.json"
        x=read(capture)
        if not x:
            passed.append(dict(candidate_id=cid,status="NO_FIT",subset=r["subset"]))
            continue
        a=x["kwargs"]["args"]
        p=np.asarray(a[2])
        n=len(p)
        used=Counter()
        for i,j in zip(*a[3],strict=True):
            used["LENGTH" if i==j else "ANGLE"]+=1
        passed.append(dict(candidate_id=cid,status="PASS",subset=r["subset"],archive_sha=sha(capture),n_edges=n,
                           nonzero_targets=int(sum(np.diag(p)>0)),missing_or_zero_targets=int(sum(np.diag(p)<=0)),
                           length_terms=used["LENGTH"],angular_terms=used["ANGLE"],
                           nonzero_d_min_A=float(np.sqrt(np.diag(p)[np.diag(p)>0]).min()) if np.any(np.diag(p)>0) else None,
                           nonzero_d_max_A=float(np.sqrt(np.diag(p)[np.diag(p)>0]).max()) if np.any(np.diag(p)>0) else None))
    store(OUT/"gfnff_archived_target_audit.csv",passed)
    return passed


def main():
    rows_=read(OLD/"perturbation_manifest.json")
    assert len(rows_)==304
    output=[]
    evidence=[]
    mapping=[]
    status=[]
    with ProcessPoolExecutor(max_workers=12,initializer=init) as pool, (OUT/"graph_records.jsonl").open("x",buffering=1) as f:
        for m,a,b,detail in pool.map(one,rows_,chunksize=2):
            status.append(m)
            output.extend(a)
            mapping.extend(b)
            f.write(jdump(detail)+"\n")
    store(OUT/"graph_extraction_comparison.csv",output)
    store(OUT/"periodic_edge_mapping.csv",mapping)
    store(OUT/"graph_stage_status.csv",status)
    references=target_matrix_audit(rows_)
    lifts=lift_control()
    diagnosis=explain_AUROC()
    calibration=read(OLD/"perturbation_analysis_summary.json")
    staged={}
    for subset,stage in sorted({(r["subset"],r["stage"]) for r in status}):
        all_=[r for r in status if (r["subset"],r["stage"])==(subset,stage)]
        valid=[r for r in all_ if r["status"]=="PASS"]
        base={}
        for name in ("ALGORITHM_SAME_CELL","STRATEGY4_EFFECT","SOURCE_TO_FIXED_STAGE","SOURCE_TO_SERIALIZED_STAGE"):
            rr=[r for r in mapping if r["subset"]==subset and r["stage"]==stage and r["comparison"]==name]
            base[name]=Counter(v["graph_relation"] for v in rr)
            vals=[v["recall"] for v in rr if v.get("recall") is not None]
            base[name+"_mean_edge_recall"]=float(np.mean(vals)) if vals else None
            base[name+"_edge_score_n"]=len(vals)
        staged[subset+"|"+stage]=dict(n=len(all_),n_valid=len(valid),same_algorithm=sum(r["algorithm_edges_equal"] for r in valid),
               changed_cell=sum(r["encoder_changed_cell"] for r in valid),n_clipping=sum(r["pre_serial_outside"]>0 for r in valid),
               n_label_loss=sum((r["label_loss"] or 0)>0 for r in valid),experiments=base)
    save(OUT/"graph_semantics_examples.json",dict(lift_controls=lifts,representatives=[r for r in mapping if r["candidate_id"]
          in ("M0-0006","M1-0152","M1-0104","A-CIF-01","A-CIF-07")],stages=staged))
    save(OUT/"A_summary.json",dict(stages=staged,lift_controls=lifts,matrix_audit=dict(n=len(references),
         term_missing=sum(x.get("missing_or_zero_targets",0) for x in references),
         all_terms=sum(x.get("n_edges",0) for x in references)),AUROC_evidence=diagnosis,prior_ranks=calibration["ranks_and_stability"]["primary"],
         missing_S2={"generated":68,"control":8}))
    print("P2.0 A",len(status),Counter(r["status"] for r in status),len(mapping),flush=True)


if __name__=="__main__":
    main()
