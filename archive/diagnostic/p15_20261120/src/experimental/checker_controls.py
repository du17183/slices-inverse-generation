"""Check mathematical invariants and the official CIF→SLICES→SLI2Cry control path."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES
from slices.tobascco_net import Net

from periodic_graph_equivalence import equivalent,matvec
from periodic_graph_validator import Graph,add,duplicate_types,parse_text,sub,validate


def synthetic():
    a=Graph(["Na","Cl"],[(0,1,(0,0,0)),(0,1,(1,0,0)),(0,1,(0,1,0)),(0,1,(0,0,1))])
    transform=((1,2,0),(0,1,1),(0,0,1))
    d=[(3,-2,1),(-2,3,0)]
    edges=[]
    for i,j,n in a.edges:
        v=add(matvec(n,transform),sub(d[j],d[i]))
        edges.append((1-j,1-i,tuple(-x for x in v)))
    b=Graph(["Cl","Na"],list(reversed(edges)))
    assert equivalent(a,b)=="EQUIVALENT"
    assert equivalent(a,Graph(a.symbols,a.edges[:-1]+[(0,1,(0,0,2))]))=="DIFFERENT_WINDING"
    assert duplicate_types([(0,1,(1,0,0)),(1,0,(-1,0,0)),(0,1,(1,0,0)),
                            (0,1,(0,1,0))])==(1,1,1)
    assert validate(a)["audited_graph_valid"]
    assert not validate(Graph(["Na"],[(0,0,(1,1,0)),(0,0,(-1,1,0)),(0,0,(0,0,1))]))["audited_graph_valid"]


def property_key(r):
    return tuple(round(float(r[name]),8) for name in ("formation_energy_per_atom","band_gap"))


def prepare(parent,out):
    synthetic()
    data=parent/"upstream/MatterGPT/0_dataset"
    values=json.loads((data/"cifs_filtered.json").read_text())
    refs={property_key(z):i for i,z in enumerate(values)}
    lens=Counter(map(property_key,values))
    prior=json.loads((parent/"results/baseline/reference_controls/manifest.json").read_text())
    choices=[(r["reference_index"],"parent_reference12",r["candidate_id"]) for r in prior]
    for split in ("train","val"):
        train=list(csv.DictReader((data/f"{split}_data.csv").open()))
        train.sort(key=lambda r:hashlib.sha256(("p15-CIF:"+r["SLICES"]).encode()).hexdigest())
        added=0
        for r in train:
            key=property_key(r)
            if lens[key]!=1 or refs[key] in {i for i,_,_ in choices}:
                continue
            choices.append((refs[key],split,r["crystal_system"]))
            added+=1
            if added==4:
                break
    parser=SLICES(relax_model="none")
    rows=[]
    for j,(index,source,tag) in enumerate(choices):
        rec={"candidate_id":f"A-CIF-{j:02d}","reference_index":index,"source":source,"source_tag":tag,
             "decode_eligible":False}
        rows.append(rec)
        try:
            struct=Structure.from_str(values[index]["cif"],fmt="cif")
            rec["SLICES"]=parser.structure2SLICES(struct,strategy=4)
            graph=parse_text(rec["SLICES"])
            rec["native_parse"]=True
            rec["native_graph"]=bool(parser.check_SLICES(rec["SLICES"],4))
            rec["decode_eligible"]=rec["native_graph"]
            rec.update(validate(graph))
            raw,basis=parser.convert_graph()
            net=Net(raw,dim=3)
            net.voltage=basis
            net.simple_cycle_basis()
            rec["native_lattice_basis_status"]=net.get_lattice_basis()
        except Exception as exc:
            rec["error"]=f"{type(exc).__name__}: {exc}"
    with (out/"checker_control_manifest.json").open("x") as f:
        json.dump(rows,f,indent=2)
    print("synthetic PASS, encoded",sum("SLICES" in r for r in rows),"of",len(rows),flush=True)


def compare(parent,out):
    values=json.loads((parent/"upstream/MatterGPT/0_dataset/cifs_filtered.json").read_text())
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,
                             attempt_supercell=False,comparator=ElementComparator())
    decoded={r["candidate_id"]:r for r in map(json.loads,(out/"checker_control_decode/decode_progress.jsonl").read_text().splitlines())}
    rows=json.loads((out/"checker_control_manifest.json").read_text())
    for rec in rows:
        d=decoded[rec["candidate_id"]]
        rec["reconstruction_status"]=d["decode_status"]
        if d["decode_status"]!="FULL_STRUCTURE_RETURNED":
            continue
        try:
            base=Structure.from_str(values[rec["reference_index"]]["cif"],fmt="cif")
            st=Structure.from_file(d["structures"][-1])
            rec["reference_structure_match"]=bool(matcher.fit(base,st))
            a=parse_text(rec["SLICES"])
            b=Graph([site.specie.symbol for site in st],[tuple([i,j,(x,y,z)]) for i,j,x,y,z,_ in d["reconstructed_edges"]])
            rec["representation_invariant_result"]=equivalent(a,b)
            rec["previous_literal_rule"]=d["direct_labelled_edges_exact"]
            tolerances=(0.001,0.01,0.05,0.1)
            rec["reference_symmetry_sweep"]={f"{v}":SpacegroupAnalyzer(base,symprec=v).get_crystal_system()
                                             for v in tolerances}
            rec["reconstruction_symmetry_sweep"]={f"{v}":SpacegroupAnalyzer(st,symprec=v).get_crystal_system()
                                                  for v in tolerances}
        except Exception as exc:
            rec["comparison_error"]=f"{type(exc).__name__}: {exc}"
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/"checker_unit_tests.csv").open("x",newline="") as f:
        wr=csv.DictWriter(f,fields);wr.writeheader();wr.writerows(rows)
    print("controls",len(rows),"matched",sum(r.get("reference_structure_match",False) for r in rows),
          "topology",Counter(r.get("representation_invariant_result","NA") for r in rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","compare"))
    ap.add_argument("--parent",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    (prepare if a.phase=="prepare" else compare)(a.parent,a.out)
