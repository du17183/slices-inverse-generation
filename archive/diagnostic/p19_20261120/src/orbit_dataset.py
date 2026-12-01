"""Use the pinned native selected graph cell and explicitly check spglib maps."""
import csv
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import traceback
import warnings

import numpy as np
import spglib
from pymatgen.analysis.structure_matcher import ElementComparator,StructureMatcher
from pymatgen.core import Lattice, Structure
from slices.core import SLICES

from p19_common import CIFS, OUT, SPLIT, gkeys, jdump, save, store
from periodic_graph_validator import Graph, graph_state, parse_text

ENCODER=None


def initialize():
    global ENCODER
    if spglib.__version__!="2.7.0":
        raise ValueError("unexpected spglib version")
    warnings.filterwarnings("ignore")
    ENCODER=SLICES(relax_model="none",graph_method="econnn")


def system(number):
    for upper,label in ((2,"triclinic"),(15,"monoclinic"),(74,"orthorhombic"),(142,"tetragonal"),
                        (167,"trigonal"),(194,"hexagonal"),(230,"cubic")):
        if number<=upper:
            return label
    raise ValueError(f"invalid SG {number}")


def typed(s):
    return s.lattice.matrix,s.frac_coords,np.asarray(s.atomic_numbers)


def site_groups(spatial,groups,symbols,letters,labels):
    collected=defaultdict(list)
    for i,g in enumerate(groups):
        collected[int(g)].append(i)
    out=[]
    for name,indices in sorted(collected.items()):
        if len({symbols[i] for i in indices})!=1:
            raise ValueError("spglib orbit mixes elements")
        out.append(dict(id=name,sites=indices,multiplicity=len(indices),element=symbols[indices[0]],
                        letters=sorted({letters[i] for i in indices}),
                        site_symmetry=sorted({labels[i].replace(" ","") for i in indices})))
    return out


def ds_record(s):
    d=spglib.get_symmetry_dataset(typed(s),symprec=.01,angle_tolerance=5.)
    if d is None:
        raise ValueError("spglib failed")
    std=Structure(d.std_lattice,d.std_types,d.std_positions)
    symbols=[site.specie.symbol for site in s]
    expected_coords=EMAIL_REDACTED_matrix.T+d.origin_shift
    distances=std.lattice.get_all_distances(expected_coords,d.std_positions)
    links=[]
    for i,primitive in enumerate(d.mapping_to_primitive):
        eligible=np.flatnonzero((d.std_mapping_to_primitive==primitive)&(d.std_types==s.atomic_numbers[i]))
        nearest=float(distances[i,eligible].min()) if len(eligible) else None
        matched=[int(j) for j in eligible if distances[i,j]<=.0200001]
        links.append(dict(source_site=i,primitive_id=int(primitive),conventional_images=eligible.tolist(),
                          affine_verified_images=matched,min_image_distance_A=nearest))
    record=dict(space_group=int(d.number),hall_number=int(d.hall_number),hall=d.hall,choice=d.choice,
        international=d.international,crystal_system=system(d.number),wyckoff=list(d.wyckoffs),
        site_symmetry=list(d.site_symmetry_symbols),equivalent_atoms=d.equivalent_atoms,
        crystallographic_orbits=d.crystallographic_orbits,operations=dict(rotations=d.rotations,translations=d.translations),
        transformation_matrix=d.transformation_matrix,origin_shift=d.origin_shift,primitive_lattice=d.primitive_lattice,
        standard_rotation_matrix=d.std_rotation_matrix,map_primitive=d.mapping_to_primitive,
        std_map_primitive=d.std_mapping_to_primitive,original_to_standard=links,
        orbits=site_groups(s.frac_coords,d.equivalent_atoms,symbols,d.wyckoffs,d.site_symmetry_symbols),
        crystallographic_groups=site_groups(s.frac_coords,d.crystallographic_orbits,symbols,d.wyckoffs,d.site_symmetry_symbols))
    return d,std,record


def standard_info(s):
    w=spglib.get_symmetry_dataset(typed(s),symprec=.01,angle_tolerance=5.)
    if w is None:
        return None
    return dict(space_group=int(w.number),hall_number=int(w.hall_number),wyckoff=list(w.wyckoffs),
                equivalence=w.equivalent_atoms,groups=site_groups(s.frac_coords,w.equivalent_atoms,
                  [site.specie.symbol for site in s],w.wyckoffs,w.site_symmetry_symbols))


def align_cells(raw,cell,da,db,sa,sb):
    if raw is cell:
        return dict(status="IDENTITY",raw_to_encoded=[[i] for i in range(len(raw))])
    if da.number!=db.number or len(sa)!=len(sb):
        return dict(status="INCONCLUSIVE",reason="standard cells not same site count or SG")
    matcher=StructureMatcher(ltol=.01,stol=.035,angle_tol=1,primitive_cell=False,scale=False,
                             attempt_supercell=False,comparator=ElementComparator())
    result=matcher.get_transformation(sa,sb)
    if result is None:
        return dict(status="INCONCLUSIVE",reason="no standard setting correspondence")
    change,shift,mapping=result
    if abs(round(np.linalg.det(change)))!=1 or None in mapping or len(set(mapping))!=len(sa):
        return dict(status="INCONCLUSIVE",reason="disallowed standard cell transform")
    transformed=sb*change
    moved=transformed.frac_coords+shift
    distance=sa.lattice.get_all_distances(sa.frac_coords,moved)
    maxd=max(float(distance[i,j]) for i,j in enumerate(mapping))
    types_ok=all(sa[i].specie==transformed[j].specie for i,j in enumerate(mapping))
    if not types_ok or maxd>.03:
        return dict(status="INCONCLUSIVE",reason="metric/site check of standard mapping failed",max_A=maxd)
    links=[]
    for k in da.mapping_to_primitive:
        js=[mapping[i] for i,t in enumerate(da.std_mapping_to_primitive) if t==k]
        primitives={db.std_mapping_to_primitive[j] for j in js}
        links.append([i for i,p in enumerate(db.mapping_to_primitive) if p in primitives])
    if not all(links):
        return dict(status="INCONCLUSIVE",reason="missing site maps despite standard match")
    return dict(status="STANDARD_AFFINE_MATCH",raw_to_encoded=links,standard_site_map=mapping,
                enc_std_to_raw_std_basis=change,enc_std_shift=shift,max_standard_displacement_A=maxd)


def extract(request):
    group,text=request
    i=group["representative"]
    row=dict(structure_id=f"CIF-{i:04}",cif_index=i,split=group["split"],source_group_members=group["group_members"],
             cif_sha256=hashlib.sha256(text.encode()).hexdigest())
    try:
        raw=Structure.from_str(text,fmt="cif")
        if not raw.is_ordered:
            raise ValueError("disordered CIF occupancy")
        cell,(numbers,pairs,images,prefix)=ENCODER._run_with_primitive_fallback(
            raw,lambda s:(s,ENCODER._crystal_graph_rep(s)))
        sym=[s.specie.symbol for s in cell]
        edges=sorted(gkeys(Graph(sym,[(int(i),int(j),tuple(map(int,n))) for (i,j),n in zip(pairs,images,strict=True)])))
        text_encoded=ENCODER.get_slices_by_strategy(4,sym,pairs,images,prefix)
        parsed=parse_text(text_encoded)
        if parsed.symbols!=sym or gkeys(parsed)!=set(edges):
            raise ValueError("internal SLICES roundtrip node or edge change")
        da,sa,ra=ds_record(raw)
        db,sb,rb=ds_record(cell)
        try:
            link=align_cells(raw,cell,da,db,sa,sb)
        except (ValueError,TypeError,IndexError) as e:
            link=dict(status="INCONCLUSIVE",reason=f"{type(e).__name__}: {e}")
        loose=spglib.get_symmetry_dataset(typed(cell),symprec=.05,angle_tolerance=5.)
        graph=graph_state(sym,edges)
        std=standard_info(sb)
        row.update(status="PASS",n_original=len(raw),n_encoded=len(cell),n_standard=len(sb),source_cif=raw.as_dict(),
                   encoding_cell=cell.as_dict(),standard_cell=sb.as_dict(),symbols=sym,edges=edges,text=text_encoded,
                   composition=sorted(Counter(sym).items()),encoded_sg=int(prefix) if prefix is not None else None,
                   sg=int(db.number),crystal_system=system(db.number),loose_sg=int(loose.number) if loose is not None else None,
                   n_edges=len(edges),periodic_rank=graph["periodic_rank"],components=graph["components"],
                   voltage_index=graph["lattice_index"],raw_symmetry=ra,encoding_symmetry=rb,standard_symmetry=std,
                   orbit_sizes=sorted(o["multiplicity"] for o in rb["crystallographic_groups"]),
                   complete_view=(graph["periodic_rank"]==3 and graph["components"]==1),original_to_encoder=link)
        if std:
            row["label_profile"]=sorted((o["element"],o["multiplicity"],o["letters"],o["site_symmetry"]) for o in std["groups"])
        return row
    except Exception as e:
        row.update(status="FAIL",error=f"{type(e).__name__}: {e}",traceback=traceback.format_exc())
        return row


def concise(row):
    names=("structure_id","cif_index","split","status","n_original","n_encoded","n_standard","sg","encoded_sg",
           "crystal_system","loose_sg","n_edges","periodic_rank","components","voltage_index","cif_sha256","error")
    result={k:row.get(k) for k in names}
    for key in ("source_cif","encoding_cell","standard_cell","raw_symmetry","encoding_symmetry",
                "standard_symmetry","original_to_encoder","composition","orbit_sizes","label_profile"):
        if key in row:
            result[key]=jdump(row[key])
    return result


def main():
    groups=json.loads(SPLIT.read_text())["groups"]
    raw=json.loads(CIFS.read_text())
    assert len(groups)==2379
    inputs=[(g,raw[g["representative"]]["cif"]) for g in groups]
    with ProcessPoolExecutor(max_workers=14,initializer=initialize) as pool,\
         gzip.open(OUT/"orbit_dataset.jsonl.gz","xt") as binary,\
         (OUT/"wyckoff_orbit_dataset.csv").open("x",newline="") as f:
        writer=None
        counts=Counter()
        for n,row in enumerate(pool.map(extract,inputs,chunksize=4),1):
            binary.write(jdump(row)+"\n")
            data=concise(row)
            if writer is None:
                campos=("source_cif","encoding_cell","standard_cell","raw_symmetry","encoding_symmetry",
                        "standard_symmetry","original_to_encoder","composition","orbit_sizes","label_profile")
                writer=csv.DictWriter(f,list(dict.fromkeys([*data,*campos])))
                writer.writeheader()
            writer.writerow(data)
            counts[row["status"]]+=1
            if n%100==0 or n==len(groups):
                print(n,counts,flush=True)
    save(OUT/"orbit_dataset_receipt.json",{"n":len(groups),"statuses":counts,"spglib":spglib.__version__})


if __name__=="__main__":
    main()
