"""Qualify a fixed response from the Alexandria 3D PBE public route."""
from collections import Counter,defaultdict
import json
import math

from pymatgen.core import Structure

from io26 import FROZEN,HERE,CONTRACT,load,rows,digest,json_out,csv_out,text_sha
from structures26 import molecule,composition_key,comparator,pair,encode_item

METHOD="gga_x_pbe + gga_c_pbe"
RECEIPT=HERE/"logs/remote/alex_pbe_target.body"


def make_structure(a):
    elements={}
    for s in a["species"]:
        if len(s["chemical_symbols"])!=1 or s["concentration"]!=[1.0]:
            raise ValueError("mixed occupancy")
        elements[s["name"]]=s["chemical_symbols"][0]
    if a["dimension_types"]!=[1,1,1]:
        raise ValueError("not 3D")
    s=Structure(a["lattice_vectors"],[elements[n] for n in a["species_at_sites"]],
                a["cartesian_site_positions"],coords_are_cartesian=True)
    if len(s)!=a["nsites"] or len(s)>20 or not math.isfinite(s.volume) or s.volume<=0:
        raise ValueError("inconsistent structure")
    return s


def target_proof():
    doc=load(RECEIPT)
    raw=load(FROZEN/"raw/cifs_filtered.json")
    heldout=defaultdict(list)
    for r in rows(FROZEN/"metadata/structure_groups.csv"):
        if r["split"] in {"val","test"}:
            s=molecule(raw[int(r["source_cif_index"])]["cif"])
            heldout[composition_key(s.composition)].append((r["group_id"],s))
    target=CONTRACT["frozen_targets"]
    matcher=comparator()
    seen=set()
    found=defaultdict(list)
    out=[]
    stats=Counter()
    for rec in doc["data"]:
        a=rec["attributes"]
        ident=rec["id"]
        if ident in seen or ident!=a["immutable_id"] or not a["last_modified"]:
            raise ValueError(f"unresolved row identity {ident}")
        seen.add(ident)
        if a["_alexandria_xc_functional"]!=METHOD:
            raise ValueError(f"unexpected functional at {ident}")
        energy=a["_alexandria_formation_energy_per_atom"]
        gap=a["_alexandria_band_gap"]
        if not (abs(energy-target["eform"])<=target["half_width_eform"] and
                abs(gap-target["gap"])<=target["half_width_gap"]):
            raise ValueError(f"target query returned out-of-window row {ident}")
        s=make_structure(a)
        key=composition_key(s.composition)
        prot=[]
        dupe=[]
        for other,s2 in heldout.get(key,[]):
            stats["heldout_checks"]+=1
            rep=pair(matcher,s,s2)
            if rep!="DISTINCT":
                prot.append(f"{other}:{rep}")
        for other,s2 in found[key]:
            stats["source_duplicate_checks"]+=1
            rep=pair(matcher,s,s2)
            if rep!="DISTINCT":
                dupe.append(f"{other}:{rep}")
        found[key].append((ident,s))
        _,encode,seq,error=encode_item((ident,s,None))
        cif=s.to(fmt="cif")
        rev=pair(matcher,s,molecule(cif))
        stats["cif_roundtrip_"+rev]+=1
        stats["encode_"+encode]+=1
        stats["heldout_flagged"]+=bool(prot)
        stats["duplicate_flagged"]+=bool(dupe)
        provisional=encode=="PASS" and rev=="MATCH" and not (prot or dupe)
        stats["provisional"]+=provisional
        out.append(dict(Dataset_ID="P26-SRC-ALEXANDRIA-PBE-API",Structure_ID=ident,
                 Retrieved_UTC=doc["meta"]["time_stamp"], Last_Modified=a["last_modified"],
                 Raw_Row_SHA256=text_sha(json.dumps(rec,ensure_ascii=False,sort_keys=True,separators=(",",":"))),
                 Composition=s.composition.reduced_formula,Formation_Energy_eV_per_atom=energy,
                 Band_Gap_eV=gap,XC_Functional=METHOD,Release_Membership="UNVERIFIED",
                 CIF=cif,CIF_SHA256=text_sha(cif),CIF_Roundtrip=rev,
                 Native_Sequence_Check=encode,Sequence_Error=error,SLICES=seq,
                 Heldout_Flags="|".join(prot),Local_Duplicate_Flags="|".join(dupe),
                 Admission="PROOF_ONLY",Provisional_Structure_Check=provisional))
    csv_out("data/alexandria_pbe_proof.csv",out)
    json_out("data/alexandria_pbe_proof_summary.json",dict(
        data_rows=len(out),raw_sha256=digest(RECEIPT),counts=dict(stats),
        response_time=doc["meta"]["time_stamp"],api_version=doc["meta"]["api_version"],
        proof_has_next_page=doc["meta"]["more_data_available"],
        property_ranges={k:[min(r[k] for r in out),max(r[k] for r in out)]
                        for k in ("Formation_Energy_eV_per_atom","Band_Gap_eV")}))
    print(f"{len(out)} independently identified rows; {dict(stats)}")


if __name__=="__main__":
    target_proof()
