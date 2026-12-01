"""Known-geometry, connected dispatch and primary graph-validation contracts."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from common75 import *
from component_reconstructor import ComponentAwareReconstructor, Observations
from matrix74 import tuple_text
from synthetic74 import fixtures
from eos75 import standard_legacy
from validators74 import accept
from constraints import Grammar
from common73 import vocabularies


def oracle_observations(f,text,*,cell_export=False,anchors=False,edge_filter=lambda x:True):
    cell=np.asarray(f["known_cell_A"])
    frac=np.asarray(f["truth_frac"])
    cart=frac@cell
    edges=f["input_edges"]
    mapped={i:(cart[v]-cart[u]+np.array(t)@cell).tolist() for i,(u,v,*t) in enumerate(edges)
            if edge_filter((u,v,*t))}
    coords={comp[0]:cart[comp[0]].tolist() for comp in f["intended_components"]} if anchors else {}
    return Observations(edge_vectors=mapped,cell=f["known_cell_A"] if cell_export else None,
                        anchors=coords,source=f"known synthetic {f['name']}")


def actual(f, out):
    model=out["family"]
    cell=np.asarray(f["known_cell_A"])
    target=np.asarray(f["truth_frac"])@cell
    if model["fixed_global_origin"]==0:
        target=target-target[0]
    base=np.array(model["particular_A"])
    V=np.array(model["nullspace"])
    rhs=np.vstack((target,cell))
    err=rhs-base
    projected=V@(V.T@err)
    assert np.max(np.abs(err-projected))<1e-10
    return float(np.max(np.abs(err-projected)))


def decoded(f,out):
    assert isinstance(out["cif"],str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a=Structure.from_str(out["cif"],fmt="cif")
    cell=np.array(f["known_cell_A"])
    u=np.asarray(f["truth_frac"])
    assert len(a)==len(u) and [x.symbol for x in a.species]==f["elements"]
    assert np.allclose(EMAIL_REDACTED.T,cell@cell.T,rtol=0,atol=1e-6)
    dx=a.frac_coords-u
    dx-=np.rint(dx)
    assert np.max(np.abs(dx@cell))<1e-6
    return float(np.sqrt(np.mean(np.sum((dx@cell)**2,axis=1))))


def cases():
    base=list(fixtures())
    for q in base:yield q
    double=next(x for x in base if x["name"]=="double6")
    original=double["input_edges"]
    a=[e for e in original if e[0]!=e[1] or (e[0]==0 and e[2:]==[1,0,0])
       or (e[0]==3 and e[2:]!=[1,0,0])]
    # Same integer chart, two components whose cycle ranks 1 and 2 sum to 3.
    yield double|dict(name="complementary_ranks",input_edges=a,slices=tuple_text(double["elements"],a))
    b=original+[original[0]]
    yield double|dict(name="true_duplicate",input_edges=b,slices=tuple_text(double["elements"],b))
    new_pos=np.array(double["truth_frac"])
    new_pos[3:]+=np.array([.047,.017,-.036])
    yield double|dict(name="double_shifted",truth_frac=new_pos.tolist())
    yield double|dict(name="double_rescaled_cell",known_cell_A=[[6.1,0.,0.],[0.,7.3,0.],[0.,0.,8.4]])


def synthetic(engine):
    all_records=[]
    receipts=[]
    for f in cases():
        started=time.monotonic()
        tag=f["name"];text=f["slices"]
        a=engine.reconstruct(text,sample_id=tag)
        if tag=="connected_index2":
            assert a["status"]=="UNSUPPORTED_INPUT"
            full=[a]
        else:
            assert a["status"] in {"PARAMETERIZED_RECONSTRUCTION","UNDERDETERMINED"} and not a["cif"]
            b=engine.reconstruct(text,sample_id=tag,observations=oracle_observations(f,text))
            k=len(a["graph"]["components"])
            assert b["family"]["cell_identifiable"]
            assert all(b["family"]["component_internal_identifiable"])
            assert b["family"]["cartesian_free_dim"]==3*(k-1)
            assert b["status"]==("PARAMETERIZED_RECONSTRUCTION" if k>1 else "UNIQUE_RECONSTRUCTION")
            assert actual(f,b)<1e-10
            c=engine.reconstruct(text,sample_id=tag,observations=oracle_observations(f,text,anchors=True))
            assert c["status"]=="UNIQUE_RECONSTRUCTION" and c["family"]["cartesian_free_dim"]==0
            err=decoded(f,c)
            c["truth_roundtrip_rmsd_A"]=err
            d=engine.reconstruct(text,sample_id=tag,observations=oracle_observations(f,text,cell_export=True))
            assert d["family"]["cartesian_free_dim"]==3*(k-1) and actual(f,d)<1e-10
            e=engine.reconstruct(text,sample_id=tag,observations=oracle_observations(f,text,
                         edge_filter=lambda e:e[4]==0 and e[0]!=e[1] or e[4]==0))
            assert actual(f,e)<1e-10 and not e["family"]["cell_identifiable"] and e["cif"] is None
            full=[a,b,c,d,e]
            if tag=="complementary_ranks":
                assert [x["rank"] for x in a["graph"]["voltage_subgroups"]]==[1,2]
                assert a["graph"]["joint_voltage_rank"]==3 and b["family"]["cell_identifiable"]
            if tag=="true_duplicate":
                assert len(a["graph"]["raw_edges"])==len(f["input_edges"]) and a["graph"]["raw_edges"][0]==a["graph"]["raw_edges"][-1]
            if tag in {"connected_one_node","connected6"}:
                direct=standard_legacy(text,tag,75)
                routed=engine.reconstruct(text,sample_id=tag,backend=standard_legacy)
                assert direct==routed["legacy"] and direct["stage1"], (tag,direct)
                full.append(routed)
        rec=dict(id=tag,status=a["status"],fixture=f,
              names=["graph_only","edge_vectors","edge_vectors_and_component_anchors","edge_vectors_and_cell",
                     "partial_edge_vectors","legacy_callback"][:len(full)],results=full)
        all_records.append(rec)
        receipts.append(audit_receipt(tag,f,a["status"],rec,time.monotonic()-started))
    refs={r["id"]:r for r in all_records}
    for mode in ("double_shifted","double_rescaled_cell"):
        assert refs[mode]["results"][0]["family_id"]==refs["double6"]["results"][0]["family_id"]
        assert refs[mode]["results"][2]["cif"]!=refs["double6"]["results"][2]["cif"]
    tests=[]
    f=next(r["fixture"] for r in all_records if r["id"]=="double6")
    text=f["slices"]
    o=oracle_observations(f,text)
    cell=np.asarray(f["known_cell_A"])
    wrong=cell.copy()
    wrong[0,0]+=1.
    bad=engine.reconstruct(text,sample_id="hard_conflict",observations=Observations(edge_vectors=o.edge_vectors,cell=wrong))
    assert bad["status"]=="INCONSISTENT_CONSTRAINTS" and not bad["cif"]
    tests.append(bad)
    no=engine.reconstruct("not a native graph",sample_id="bad_graph")
    assert no["status"]=="UNSUPPORTED_INPUT" and no["cif"] is None
    tests.append(no)
    with patch("component_reconstructor.linear_family",side_effect=np.linalg.LinAlgError("injected numeric failure")):
        err=engine.reconstruct(text,sample_id="numeric_fail")
        assert err["status"]=="NUMERICAL_FAILURE" and not err["cif"]
        tests.append(err)
    write("synthetic_tests/geometry.json",dict(fixtures=all_records,failure_contract=tests))
    csvout("regression/synthetic.csv",receipts)
    return all_records,tests


def archived_controls(engine):
    control=read(P74/"reconstruction/connected_controls.json")
    rows={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_generation.jsonl.gz") if r["arm"]=="C2"}
    outcomes={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_outcomes.jsonl.gz") if r["arm"]=="C2"}
    result=[]
    snapshot=[]
    for item in control:
        begin=time.monotonic()
        sid=item["control"]
        record=rows[sid]
        out=outcomes[sid]
        structure=Path(out["evidence_dir"])/out["structure_json"]
        cif=Path(item["control_cif"])
        assert sha(cif)==item["control_cif_sha"] and out["reasonable"]
        encoded=cif.read_text()
        receipt=dict(status="UNIQUE_RECONSTRUCTION", provenance="FROZEN_LEGACY_ENDPOINT_REPLAY",
                     scientific_uniqueness=False,
                     structure_sha256=sha(structure),cif_sha256=sha(cif),cif_text=encoded,
                     frozen_geometry_accepted=True)
        def backend(text,sample_id,seed):
            # This comparator routes the original decoded endpoint, never an EOS candidate.
            assert text==record["slices"] and sample_id==sid
            return receipt
        routed=engine.reconstruct(record["slices"],sample_id=sid,backend=backend,seed=record["rng_seed"]+record["candidate_id"])
        assert routed["status"]=="UNIQUE_RECONSTRUCTION" and routed["legacy"]==receipt
        assert routed["legacy"]["cif_text"]==encoded
        result.append(audit_receipt(sid,record["token_ids"],"FULL_ENDPOINT",routed,time.monotonic()-begin))
        snapshot.append(dict(sample_id=sid,stage="ARCHIVED_BYTE_IDENTICAL",cif=str(cif),cif_sha256=sha(cif),
                             JSON=str(structure),JSON_sha256=sha(structure),source=out["source"],reasonable=out["reasonable"]))
    csvout("regression/connected_145.csv",result)
    write("regression/legacy_archive_145.json",snapshot)
    sample=min(control,key=lambda a:a["control_edges"])["control"]
    row=rows[sample]
    s=standard_legacy(row["slices"],sample,75)
    t=engine.reconstruct(row["slices"],sample_id=sample,backend=standard_legacy)
    assert s==t["legacy"] and s["stage1"]
    return len(result),dict(sample=sample,match=True,original_standard=s)


def graph_tests(engine):
    g=Grammar(vocabularies()[0])
    receipt=[]
    for r in read(P74/"graph_validation/44_graphs.json"):
        started=time.monotonic()
        check=accept(g,r["origin"],75)
        assert check["passed"] is False and check["line"]==r["original_reject"]["line"]
        out=engine.reconstruct(r["origin"],sample_id=r["sample_id"])
        assert out["status"]=="UNSUPPORTED_INPUT" and out["cif"] is None
        receipt.append(audit_receipt(r["sample_id"],r["original_tokens"],check["branch"],out,time.monotonic()-started))
    csvout("regression/native_44.csv",receipt)
    return len(receipt)


def main():
    host()
    start=time.monotonic()
    engine=ComponentAwareReconstructor()
    tests,cases=synthetic(engine)
    controls,live=archived_controls(engine)
    rejects=graph_tests(engine)
    counts=Counter(r["status"] for q in tests for r in q["results"])
    counts.update(r["status"] for r in cases)
    write("statistics/regression.json",dict(fixtures=len(tests),result_counts=counts,typed_cases=len(cases),
             old_connected_controls=controls,live_control=live,native_rejects=rejects,seconds=time.monotonic()-start))
    print("Regression",len(tests),controls,rejects,counts,flush=True)


if __name__=="__main__":main()
