"""P18/P16 immutable geometry identities, graph gauge provenance and controls."""
from collections import Counter
import gzip
import json
from pathlib import Path

from pymatgen.core import Structure

from p19_common import OUT,P15,P16,P18,gkeys,sha,save
from prepare_dataset import archive_index,strict_hash
from periodic_graph_validator import Graph,edge_key,parse_text
from periodic_relation import check_witness,IDENTITY


def load(path):
    return json.loads(Path(path).read_text())


def decoder_gauge(decoder,row,archive,index):
    import numpy as np
    from slices.core import SLICES

    native=archive/"native_fit.json"
    s0=archive/"S0.json"
    strict_hash(native,P18,index)
    strict_hash(s0,P18,index)
    stored=load(native)
    original=parse_text(row["text"])
    n=len(original.symbols)
    if not stored:
        if n!=1:
            return dict(status="INCONCLUSIVE",reason="no archived embedding equation for multiple sites")
        return dict(status="PROVEN",offsets=[[0,0,0]],max_edge_residual=0.,max_position_residual=0.)
    decoder.from_SLICES(row["text"],4,fix_duplicate_edge=True)
    a=stored["kwargs"]["args"]
    _,c=SLICES.convert_params(np.asarray(stored["x"]),a[0],a[1]-1,a[-2],np.asarray(a[-1]))
    arc=np.asarray(a[6])@np.concatenate((np.asarray(a[5]),c),axis=0)
    graph_i,graph_j=decoder.edge_indices.T
    labels=decoder.to_jimages
    o=decoder.get_coordinates(labels,a[7],a[8],a[9])
    if not np.allclose(o,np.rint(o),atol=1e-12,rtol=0):
        raise ValueError("native spanning-tree image offset is not integral")
    x=Structure.from_dict(load(s0)).frac_coords
    known=decoder.get_coordinates(arc,a[7],a[8],a[9])
    x_r=float(np.max(np.abs(x-known)))
    q=labels+o[graph_i]-o[graph_j]
    r=float(np.max(np.abs(arc-(x[graph_j]-x[graph_i])-q)))
    offsets=np.rint(o).astype(int)
    alternate=Graph(original.symbols,[edge_key(int(i),int(j),tuple(map(int,t)))
                    for i,j,t in zip(graph_i,graph_j,q,strict=True)])
    if x_r>2e-6 or r>2e-6 or not check_witness(original,alternate,list(range(n)),IDENTITY,(-offsets).tolist()):
        return dict(status="INCONCLUSIVE",reason="arc relation failed",max_edge_residual=r,max_position_residual=x_r)
    return dict(status="PROVEN",offsets=offsets.tolist(),max_edge_residual=r,max_position_residual=x_r)


def aligned_graph(row):
    graph=parse_text(row["text"])
    cert=row.get("source_graph_gauge")
    if not cert or cert["status"]!="PROVEN":
        return graph
    offsets=cert["offsets"]
    aligned=[]
    for i,j,v in graph.edges:
        corrected=tuple(t+oi-oj for t,oi,oj in zip(v,offsets[i],offsets[j],strict=True))
        aligned.append(edge_key(i,j,corrected))
    return Graph(graph.symbols,aligned,graph.space_group)


def from_archive():
    p18=P18/"results/p18"
    p16=P16/"results/p16"
    p18index=archive_index(P18)
    p16index=archive_index(P16)
    rel=p18/"geometry_manifest.json"
    strict_hash(rel,P18,p18index)
    base=load(rel)
    assert len(base)==120 and len({x["candidate_id"] for x in base})==120
    duplicate=load(p18/"overlap_audit.json")["periodic_graph_checks"]
    roots={x["candidate_id"]:x["compared"] for x in duplicate if x["status"]=="old_fixed_graph_equivalent"}
    from slices.core import SLICES
    decoder=SLICES(relax_model="none")
    images={}
    results=[]
    for row in base:
        name=row["candidate_id"]
        archive=p18/"fixed"/name
        image=decoder_gauge(decoder,row,archive,p18index)
        images[name]=image
        for stage,file in (("S0","S0.json"),("S1","S1_archived.json")):
            data=p18/"fixed"/name/file
            dig=strict_hash(data,P18,p18index)
            results.append({**{k:row[k] for k in ("candidate_id","source","subset","target_system","text")},
                 "unit":name+"-"+stage,"cluster":roots.get(name,name),"stage":stage,"structure_sha":dig,"asset":str(data),
                 "target_mapping":"PROVEN_DECODER_SPANNING_TREE_GAUGE" if image["status"]=="PROVEN" else "NO_TRAJECTORY_IMAGE_GAUGE",
                 "source_graph_gauge":image,"structure_key":None,"symmetry_ops":None})
    base_by={r["candidate_id"]:r for r in base}
    for r in load(p16/"D_manifest.json"):
        name=r["candidate_id"]
        path=p16/"D_snapshots"/(name+".json")
        d=strict_hash(path,P16,p16index)
        obj=load(path)
        if not obj["observations"]["details"]["s2_s3_exact"]:
            raise ValueError("S2/S3 identity not established")
        row=base_by[name]
        results.append({**{k:row[k] for k in ("candidate_id","source","subset","target_system","text")},
                "unit":name+"-S2","cluster":roots.get(name,name),"stage":"S2","structure_sha":d,"asset":str(path),
                "target_mapping":"NO_TRAJECTORY_IMAGE_GAUGE","structure_key":"S2","symmetry_ops":None})
    control=load(P15/"results/p15/checker_control_manifest.json")
    known={r["reference_index"]:r for r in control}
    raw_files={}
    (OUT/"original_controls").mkdir()
    with gzip.open(OUT/"orbit_dataset.jsonl.gz","rt") as f:
        for line in f:
            row=json.loads(line)
            if row["cif_index"] not in known:
                continue
            r=known[row["cif_index"]]
            unit=r["candidate_id"]
            if row["status"]!="PASS":
                raise ValueError(f"missing CIF-derived graph identity {unit}")
            path=OUT/"original_controls"/(unit+".json")
            save(path,row["encoding_cell"])
            raw_files[row["cif_index"]]=row["structure_id"]
            results.append(dict(candidate_id=unit,source="original_CIF",subset="control",target_system=row["crystal_system"],
                 text=row["text"],unit=unit+"-original",cluster=unit,stage="original",structure_sha=sha(path),asset=str(path),
                 target_mapping="SAME_ENCODER_ECONNN_REFERENCE",structure_key=None,symmetry_ops=None,reference_index=row["cif_index"]))
    if len(raw_files)!=20 or len(results)!=304 or len({q["unit"] for q in results})!=304:
        raise ValueError(f"input assets incomplete: {len(raw_files)} original CIF, {len(results)} stage units")
    results.sort(key=lambda row:({"S0":0,"S1":1,"S2":2,"original":3}[row["stage"]],row["candidate_id"]))
    exact=[]
    import numpy as np
    for r in results:
        if r["stage"]!="S0":
            continue
        f=p18/"orbit_endpoints"/r["candidate_id"]/"verified_operations.json"
        if not f.is_file():
            continue
        strict_hash(f,P18,p18index)
        s=structure(r)
        ops=load(f)
        x=s.frac_coords
        a=x[np.asarray(ops["permutations"])]-np.einsum("sij,nj->sni",ops["rotations"],x)
        a-=np.asarray(ops["translations"])[:,None,:]-np.asarray(ops["periodic_shifts"])
        if np.max(np.abs(a))<=2e-7:
            exact.append((r,f))
    for row,path in sorted(exact,key=lambda a:(a[0]["subset"]!="generated",a[0]["unit"]))[:12]:
        row["symmetry_ops"]=str(path)
    save(OUT/"source_voltage_gauge_receipt.json",images)
    save(OUT/"perturbation_manifest.json",results)
    return results


def structure(row):
    if sha(row["asset"])!=row["structure_sha"]:
        raise ValueError("stage identity SHA mismatch")
    d=load(row["asset"])
    if row.get("structure_key"):
        d=d["structures"][row["structure_key"]]
    s=Structure.from_dict(d)
    if [site.specie.symbol for site in s]!=parse_text(row["text"]).symbols:
        raise ValueError("site identity does not match frozen SLICES node order")
    return s
