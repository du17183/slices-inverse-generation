"""Cross-split graph and source-CIF audit on the entire frozen 20k roster."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
import time
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure
from common104 import *
from equivalent_view_validator import parse, text
from equivalence_validator import Recorded, general, raw_fingerprint, voltage

warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF")
warnings.filterwarnings("ignore", category=UserWarning, module="pymatgen")
MATCHER = StructureMatcher(ltol=.2, stol=.3, angle_tol=5., primitive_cell=True, scale=True, attempt_supercell=False)

def formula(comp):
    return tuple(sorted((e.symbol, round(n, 10)) for e, n in comp.fractional_composition.items()))

def graph(row):
    if "graph" in row:
        return row["graph"]
    g = parse(row["slices"])
    if g is not None and formula(Composition(Counter(g.elements))) != row["composition_key"]:
        raise ValueError(f"graph composition against provenance: {row['structure_identity']}")
    row["graph"] = g
    return g

@lru_cache(maxsize=4000)
def structure(cif):
    s = Structure.from_str(cif, fmt="cif")
    if not s.is_ordered or not len(s) or s.volume <= 0 or not np.isfinite(s.frac_coords).all():
        raise ValueError("unordered, empty or invalid coordinates")
    return s

GEOMETRY_ERRORS=(ValueError,IndexError,ArithmeticError,RuntimeError,TypeError)
def geometric(a,b):
    out=[]
    for tag, left in a["cifs"]:
        try:
            x,y = structure(left),structure(b["geometry"])
            z=(bool(MATCHER.fit(x,y)),bool(MATCHER.fit(y,x)))
            out.append(dict(basis=tag,forward=z[0],reverse=z[1]))
        except GEOMETRY_ERRORS as error:
            out.append(dict(basis=tag,error=str(error)))
    outcome="MATCH" if any(r.get("forward") and r.get("reverse") for r in out) else (
      "UNRESOLVED" if any("error" in r or r["forward"]!=r["reverse"] for r in out) else "DISTINCT")
    return outcome,out

def main():
    start=time.monotonic()
    train_rows=load(asset(81,"manifests/D20000_rows.json"))
    p26=rows(asset(26,"reports/P26_dataset_A_manifest.csv"))
    data_source=rows(asset(81,"manifests/P81_supervised_data_manifest.csv"))
    by_id={p["structure_identity"]:p for p in data_source}
    assert len(train_rows)==len({r["group"] for r in train_rows})==20000
    frozen_local=load(ROOT/"data/raw/cifs_filtered.json")
    mp20=ROOT/"repositories/SLICES/data/mp20/train.csv"
    assert sha(mp20)==load(asset(81,"manifests/official_MP20_identity.json"))["train"]["sha256"]
    source=rows(mp20)
    train={}
    for row in train_rows:
        ref=by_id[row["group"]]
        index=int(ref["original_cif_row_0based"])
        actual=source[index]
        assert (actual["material_id"],th(actual["cif"]))==(ref["material_id"],ref["original_cif_sha256"])
        assert ref["admitted_train"]=="True" and ref["c2_replay"]=="PASS" and ref["source_split"]=="train"
        assert float(ref["formation_energy_per_atom"])==row["energy"] and text(row["ids"])==ref["slices"]
        seq=actual["cif"] if ref["sequence_cif_path"]==ref["original_cif_path"] else frozen_local[int(ref["sequence_cif_row_0based"])]["cif"]
        assert (th(seq),th(ref["slices"]))==(ref["serialized_structure_sha256"],ref["slices_sha256"])
        cifs=[("sequence_CIF",seq)]
        if seq!=actual["cif"]:
            cifs.append(("upstream_original_CIF",actual["cif"]))
        ref.update(cifs=cifs,geometry=seq,composition_key=formula(Composition(ref["composition"])), split="train",
                   label=row["energy"], system=row["system"])
        train[row["group"]]=ref
    held={}
    all_old={}
    for row in p26:
        assert th(row["CIF"])==row["CIF_SHA256"]
        rec=dict(structure_identity=row["Group_ID"], material_id=row["Source_Material_IDs"], slices=row["SLICES"],
                 cifs=[("sequence_CIF",row["CIF"])], geometry=row["CIF"], serialized_structure_sha256=row["CIF_SHA256"],
                 original_cif_sha256=row["CIF_SHA256"], slices_sha256=th(row["SLICES"]),
                 label=float(row["Formation_Energy_eV_per_atom"]), system=row["Crystal_System"],
                 split=row["Split"], composition_key=formula(Composition(row["Composition"])))
        if row["Split"]!="train":
            held[row["Group_ID"]]=rec
        all_old[row["Group_ID"]]=rec
    assert {s:sum(r["split"]==s for r in held.values()) for s in ("val","test")}=={"val":238,"test":238}
    def bins(dataset):
        result=defaultdict(list)
        for rr in dataset.values():
            result[rr["composition_key"]].append(rr)
        return result
    def compare(left,right,name,census_out,record_out):
        table=Counter()
        for a,b in ((a,b) for key in sorted(left.keys()&right.keys()) for a,b in product(left[key],right[key])):
            ga,gb=graph(a),graph(b)
            if ga is None or gb is None:
                eq={"verdict":"UNKNOWN_PARSE"}
            elif voltage(ga).bucket!=voltage(gb).bucket:
                eq={"verdict":"DIFFERENT_BUCKET"}
            else:
                # Crystal system hints are not used to rule out a geometric or graph overlap.
                eq=general(Recorded(ga.elements,ga.edges,0),Recorded(gb.elements,gb.edges,0))
            status,ev=geometric(a,b)
            sush=(a["slices_sha256"]==b["slices_sha256"])
            smat=bool(({*a["material_id"].split("|")} & {*b["material_id"].split("|")})-{""})
            scif=bool({a["original_cif_sha256"],a["serialized_structure_sha256"]} &
                      {b["original_cif_sha256"],b["serialized_structure_sha256"]})
            table.update(pairs=1, **{"E2_"+eq["verdict"]:1,"E3_"+status:1})
            table.update(exact_material=int(smat),exact_cif=int(scif),exact_slices=int(sush))
            record_out.append(dict(training_or_val_group=a["structure_identity"],val_or_test_group=b["structure_identity"],
                      comparison=name,train_material_id=a["material_id"],held_material_id=b["material_id"],
                      same_composition=True,same_material=smat,same_cif=scif,same_slices=sush,
                      e2=eq["verdict"],graph_witness=eq,e3=status,geometry_witness=ev))
        census_out[name]=dict(table)
    tri={}
    candidates=[]
    va=bins({g:r for g,r in held.items() if r["split"]=="val"})
    te=bins({g:r for g,r in held.items() if r["split"]=="test"})
    tr=bins(train)
    compare(tr,va,"D20000_vs_P26_VAL",tri,candidates)
    compare(tr,te,"D20000_vs_P26_TEST",tri,candidates)
    compare(va,te,"P26_VAL_vs_TEST",tri,candidates)
    init=load(asset(63,"manifests/input_lock.json"))["initial"]
    p17path=Path(init["path"])
    assert sha(p17path)==init["sha"]
    old_baseline=EXP/"baseline_eform_seed42"
    bp=load(old_baseline/"provenance.json")
    assert sha(old_baseline/"baseline.pt")==bp["weight_sha256"]
    p17config=load(p17path.parent/"config.json")
    assert p17config["base_weight_sha"]==bp["weight_sha256"]
    exposure=rows(asset(81,"manifests/initialization_exposure.csv"))
    used={r["group"]:all_old[r["group"]] for r in exposure if int(r["p17_M1_update_draws"])>0}
    assert len(used)==1903 and all(r["split"]=="train" for r in used.values())
    initialized=[]
    icensus={}
    compare(bins(used),va,"LOCAL_P17_EXPOSURE_vs_P26_VAL",icensus,initialized)
    compare(bins(used),te,"LOCAL_P17_EXPOSURE_vs_P26_TEST",icensus,initialized)
    emit(R/"P104_cross_split_structure_pairs.csv", candidates+initialized)
    # Independently inspect identity keys without restricting by composition.
    keys={k:defaultdict(set) for k in ("id","material","cif","text")}
    for row in [*train.values(),*held.values()]:
        k0=row["split"]
        for key, values in (("id",[row["structure_identity"]]),("material",row["material_id"].split("|")),
                            ("cif",[row["original_cif_sha256"],row["serialized_structure_sha256"]]),("text",[row["slices_sha256"]])):
            for v in values:
                if v:
                    keys[key][v].add(k0)
    exact={key:[dict(value=v,splits=sorted(s)) for v,s in values.items() if len(s)>1] for key,values in keys.items()}
    manifest=[]
    for r in [*train.values(),*held.values()]:
        g=r["structure_identity"]
        manifest.append(dict(structure_id=g,material_id=r["material_id"],split=r["split"],formation_energy_eV_per_atom=r["label"],
                        crystal_system=r["system"],composition_key=r["composition_key"],
                        original_cif_sha256=r["original_cif_sha256"],encoded_cif_sha256=r["serialized_structure_sha256"],
                        slices_sha256=r["slices_sha256"],local_P17_supervised_exposure=g in used,
                        frozen_initialization_sha256=init["sha"],source_cif_path=r.get("original_cif_path","P26_dataset_A_manifest.csv")))
    emit(M/"P104_structure_identity_manifest.csv",manifest)
    save(D/"leakage.json",dict(
        rosters=dict(train=20000,val=238,test=238),train_anchors_withP17_exposure_in_known_train=len(set(train)&set(used)),
        exposure_defined_frozen_D20000_full=False,original_official_val_test_alerts=dict(Counter(r["reason"] for r in exposure)),
        lineage=dict(initial=init,base_weight=bp["weight_sha256"],baseline_source_sha256=sha(ROOT/"scripts/baseline.py"),
                     baseline_has_direct_random_initialization=True,known_P17_rows=len(used),P103_diagnostic_n=238),
        geometry_pair_census=tri,initial_exposure_against_current_heldouts=icensus,exact_identity_cross_splits=exact,
        collisions=[r for r in candidates+initialized if r["e2"] in ("EQUAL","UNKNOWN","UNKNOWN_PARSE") or r["e3"]!="DISTINCT"
            or r["same_material"] or r["same_cif"] or r["same_slices"]],
        seconds=time.monotonic()-start))
    print(tri,icensus, len(candidates), len(initialized), flush=True)

if __name__=="__main__":
    main()
