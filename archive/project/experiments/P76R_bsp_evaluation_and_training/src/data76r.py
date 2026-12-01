"""Build P76-R cohorts from official numerical records, before any model scoring."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import warnings
from zipfile import ZipFile

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
EXP = OUT.parent
P76 = EXP / "P76_bidirectional_structure_property_mattergpt"
P26 = EXP / "P26_dataset_reconstruction/reports"
P65 = EXP / "P65_evaluation_reliability_audit"
DATA = OUT / "provenance"
TOLERANCE = dict(ltol=.2, stol=.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=False)


def sha_bytes(x):
    return hashlib.sha256(x).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def stable_id(value):
    return sha_bytes(("P76R-v1:" + value).encode())


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return list(csv.DictReader(stream))
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(name, data):
    path = OUT / name
    with path.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def csv_save(name, rows):
    path = OUT / name
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iter_array(stream):
    """Iterate the NIST JSON array in fixed chunks without materializing CFIDs."""
    buffer, i, eof = "", 0, False
    decoder = json.JSONDecoder()

    def take():
        nonlocal buffer, i, eof
        value = stream.read(1 << 20)
        buffer = buffer[i:] + value
        i = 0
        eof = not value

    take()
    while i < len(buffer) and buffer[i].isspace():
        i += 1
    if buffer[i] != "[":
        raise ValueError("NIST structure archive must be a JSON array")
    i += 1
    while True:
        while True:
            while i < len(buffer) and (buffer[i].isspace() or buffer[i] == ","):
                i += 1
            if i < len(buffer):
                break
            if eof:
                raise ValueError("NIST archive missing closing bracket")
            take()
        if buffer[i] == "]":
            if (buffer[i+1:] + stream.read()).strip():
                raise ValueError("NIST archive has trailing content")
            return
        if len(buffer)-i < 100_000 and not eof:
            take()
        while True:
            try:
                item, i = decoder.raw_decode(buffer, i)
                break
            except ValueError:
                if eof:
                    raise
                take()
        yield item


def nist_records():
    with ZipFile(DATA / "megnet_mp18.zip") as archive:
        with archive.open("megnet.json") as raw:
            yield from iter_array(io.TextIOWrapper(raw, encoding="utf-8"))


def nist_structure(raw):
    return Structure(raw["lattice_mat"], raw["elements"], raw["coords"],
                     coords_are_cartesian=raw["cartesian"])


def official_ids():
    with ZipFile(P76 / "evaluators/mp_e_form_alignnn_candidate.zip") as archive:
        manifest = json.loads(archive.read("mp_e_form_alignnn/ids_train_val_test.json"))
    groups = {v: k for k, values in manifest.items() for v in values}
    if len(groups) != sum(map(len, manifest.values())):
        raise ValueError("Overlap in official ALIGNN identifier manifest")
    return groups, {k:len(v) for k,v in manifest.items()}


def source_summary():
    meta = {}
    for r in read(DATA / "wbm_summary.csv.gz"):
        n = int(float(r["n_sites"]))
        if not 2 <= n <= 20:
            continue
        mid = r["material_id"]
        if mid in meta:
            raise ValueError("Duplicate WBM ID")
        meta[mid] = dict(label=float(r["e_form_per_atom_mp2020_corrected"]),
                         correction=float(r["e_correction_per_atom_mp2020"]), n=n,
                         cse_energy=float(r["uncorrected_energy_from_cse"]),
                         formula=Composition(r["formula"]).reduced_formula,
                         snapshot_formula=r["formula"])
    return meta


def candidate_ids(meta):
    base = sorted(meta, key=stable_id)[:900]
    formulas = defaultdict(list)
    for mid,r in meta.items():
        formulas[r["formula"]].append(mid)
    picks = {}
    for formula in sorted(formulas, key=stable_id):
        keys = sorted(formulas[formula], key=lambda k:(meta[k]["label"], stable_id(k)))
        if meta[keys[-1]]["label"]-meta[keys[0]]["label"] < .05:
            continue
        picks[formula] = list(dict.fromkeys(keys[:4]+keys[-4:]))
        if len(picks) >= 120:
            break
    return base, picks


def load_wbm_candidates():
    meta = source_summary()
    base, d3_groups = candidate_ids(meta)
    shortlist = set(base).union(*(set(x) for x in d3_groups.values()))
    with gzip.open(DATA / "mp_elemental_refs.json.gz","rt") as f:
        reference = json.load(f)
    elemental = {k:(v["energy"]+v["correction"])/sum(v["composition"].values()) for k,v in reference.items()}
    output, ledger = {}, {}
    with gzip.open(DATA / "wbm_cse.jsonl.gz", "rt") as stream:
        for i,line in enumerate(stream,1):
            record = json.loads(line)
            mid = record["material_id"]
            if mid not in shortlist:
                continue
            if mid in ledger:
                raise ValueError("Duplicate WBM CSE key")
            fields = meta[mid]
            entry = record["computed_structure_entry"]
            p = entry["parameters"]
            status = "ENTER_GEOMETRY_AUDIT"
            try:
                if entry["entry_id"] != mid or p["run_type"] != "GGA" or p["is_hubbard"]:
                    raise ValueError("RUN_TYPE_OR_ID")
                if entry["correction"] != 0 or any(float(v) for v in p["hubbards"].values()):
                    raise ValueError("CORRECTED_INPUT_OR_U")
                if not all("PAW_PBE" in u["titel"] for u in p["potcar_spec"]):
                    raise ValueError("UNEQUAL_POTENTIAL_SCHEME")
                comp = entry["composition"]
                struct = Structure.from_dict(entry["structure"])
                if (int(round(sum(comp.values()))) != fields["n"] or len(struct)!=fields["n"]
                        or not struct.is_ordered or struct.composition.reduced_formula!=fields["formula"]):
                    raise ValueError("COMPOSITION_OR_CELL")
                ref = sum(elemental[e]*v for e,v in comp.items())
                computed = (entry["energy"]-ref)/len(struct)+fields["correction"]
                delta = computed-fields["label"]
                e_delta = entry["energy"]-fields["cse_energy"]
                if not isfinite(delta) or abs(delta)>1e-4 or abs(e_delta)>1e-6:
                    raise ValueError("PUBLISHED_ENERGY_CHECK")
                output[mid] = dict(fields,material=mid,source_line=i,entry_id=entry["entry_id"],raw_sha=sha_bytes(line.encode()),
                      structure=struct.as_dict(),structure_sha=sha_bytes(json_bytes(entry["structure"])),
                      raw_eV=entry["energy"],elemental_ref_eV_cell=ref,formation_recomputed= computed,
                      correction_policy="WBM-2026-11-19 MaterialsProject2020Compatibility",
                      functional="VASP PAW-PBE GGA", raw_task_id=entry.get("data",{}).get("task_id","UNKNOWN"),
                      potcars=[v["titel"] for v in p["potcar_spec"]],energy_delta_eV=e_delta, eform_delta_eV_atom=delta)
            except (KeyError, ValueError, TypeError) as error:
                status = "EXCLUDE:"+str(error)
            ledger[mid] = status
    for mid in shortlist-ledger.keys():
        ledger[mid] = "EXCLUDE:CSE_MISSING"
    return base, d3_groups, output, ledger


def composition_bin(formula):
    # pymatgen treats the valid reduced spelling NaN as a missing numeric
    # string. The archived composition key NaN means sodium nitride.
    composition = Composition({"Na": 1, "N": 1}) if formula == "NaN" else Composition(formula)
    return tuple(sorted(composition.reduced_composition.get_el_amt_dict().items()))


def geometry_hash(s):
    positions = [
        (site.species_string, tuple(round(float(x%1),8)%1 for x in site.frac_coords))
        for site in s
    ]
    return sha_bytes(json_bytes([s.lattice.matrix.round(8).tolist(), sorted(positions)]))


def e3(matcher, a, b):
    if geometry_hash(a)==geometry_hash(b):
        return "GEOMETRY_HASH"
    fwd, rev = matcher.fit(a,b), matcher.fit(b,a)
    if fwd and rev:
        return "E3_EQUAL"
    if fwd or rev:
        return "E3_ONE_WAY"
    return "DIFFERENT"


def historical_panel():
    ext = [r for r in read(P76 / "evaluators/ALIGNN_eform_exposure.csv")
           if r["panel"]=="official_MP20_repeated_formula" and r["exposure"]=="id_test"]
    if len(ext)!=77:
        raise ValueError(f"Wrong history cohort {len(ext)}")
    rows = {}
    lookups = {r["group"]:r for r in read(P65 / "p0_validation/holdout_admission.csv")}
    for key in ("val","test"):
        pane = ROOT / "repositories/SLICES/data/mp20" / f"{key}.csv"
        whole = read(pane)
        for r in ext:
            _, split, index = r["group"].split("-")
            if split!=key:
                continue
            source = whole[int(index)]
            a = lookups[r["group"]]
            if source["material_id"]!=r["material"] or sha_bytes(source["cif"].encode())!=a["cif_sha"]:
                raise ValueError("P76 historical row/CIF identity disagrees")
            rows[r["material"]] = dict(r, source_csv=str(pane), source_row_0based=index,
                                      frozen_CIF=source["cif"], frozen_CIF_SHA256=a["cif_sha"])
    if len(rows)!=77:
        raise ValueError("Historical material IDs are not one-to-one")
    return rows


def build_bank(formulas, history):
    official, per = official_ids()
    mp18, source_ids, issues, old = defaultdict(list), set(), [], {}
    for r in nist_records():
        mid = r["id"]
        if mid in source_ids:
            raise ValueError(f"Duplicate MP18 key {mid}")
        source_ids.add(mid)
        if mid in history:
            old[mid]=dict(label=r["e_form"], atoms=r["atoms"])
        if mid not in official:
            continue
        formula = composition_bin(Counter(r["atoms"]["elements"]))
        if formula not in formulas:
            continue
        try:
            struct = nist_structure(r["atoms"])
            if not struct.is_ordered or composition_bin(struct.composition)!=formula:
                raise ValueError("DISORDERED_OR_FORMULA_MISMATCH")
            mp18[formula].append((mid,official[mid],struct.as_dict()))
        except (KeyError, TypeError, ValueError) as error:
            issues.append((mid,formula,repr(error)))
    pmg_count = Counter()
    for r in read(P26 / "P26_dataset_A_manifest.csv"):
        formula = composition_bin(r["Composition"])
        pmg_count[r["Split"]] += 1
        if formula not in formulas:
            continue
        try:
            if sha_bytes(r["CIF"].encode()) != r["CIF_SHA256"]:
                raise ValueError("CIF identity")
            structure = Structure.from_str(r["CIF"],fmt="cif")
            if composition_bin(structure.composition)!=formula:
                raise ValueError("Composition mismatch")
            mp18[formula].append(("local:"+r["Structure_ID"],"project_"+r["Split"],structure.as_dict()))
        except (KeyError, TypeError, ValueError) as error:
            issues.append((r["Structure_ID"],formula,repr(error)))
    identity=dict(rows_nist=len(source_ids), alignn_ids_per_split=per,
                  missing_alignn_ids=sorted(set(official)-source_ids),
                  nist_outside_alignn_ids=sorted(source_ids-set(official)),
                  project_counts=pmg_count, nist_relevant=sum(1 for matches in mp18.values() for v in matches if v[1].startswith("id_")),
                  project_relevant=sum(1 for matches in mp18.values() for v in matches if v[1].startswith("project_")),
                  parse_issues=[dict(material=i,formula=f,error=e) for i,f,e in issues])
    return mp18, identity, old, {formula for _,formula,_ in issues}


def audit_77(history, old):
    rows=[]
    raw=[]
    matcher=StructureMatcher(**TOLERANCE)
    for mid,r in history.items():
        mp20 = Structure.from_str(r["frozen_CIF"],fmt="cif")
        pred_label = float(r["published_test_label"])
        label = float(r["p76_formation_label"])
        a = old.get(mid)
        mp18_archive_value = a["label"] if a else None
        shape = nist_structure(a["atoms"]) if a else None
        match = e3(matcher,mp20,shape) if shape else "UNKNOWN"
        delta = label-pred_label
        rows.append(dict(
            material_id=mid, frozen_row_id=r["group"], mp20_source=r["source_csv"],
            mp20_source_row_0based=r["source_row_0based"], mp20_cif_sha256=r["frozen_CIF_SHA256"],
            mp18_archive_release="MP 2018.06.01 via NIST MEGNet", mp20_archive_release="SLICES MP-20 frozen snapshot",
            mp18_structure_sha256=geometry_hash(shape) if shape else "UNKNOWN",
            alignn_published_label_eV_atom=pred_label, mp18_archive_label_eV_atom=mp18_archive_value,
            mp20_label_eV_atom=label, mp20_minus_alignn_eV_atom=delta, over_0p10=abs(delta)>.1,
            structure_relation=match, mp18_sites=len(shape) if shape else None, mp20_sites=len(mp20),
            mp18_volume_per_atom=shape.volume/len(shape) if shape else None, mp20_volume_per_atom=mp20.volume/len(mp20),
            mp18_task_id="UNKNOWN",mp20_task_id="UNKNOWN",mp18_ionic_initial="UNKNOWN",mp20_ionic_initial="UNKNOWN",
            mp18_raw_energy="UNKNOWN",mp20_raw_energy="UNKNOWN",mp18_elemental_reference="UNKNOWN",
            mp20_elemental_reference="UNKNOWN",mp18_correction="UNKNOWN",mp20_correction="UNKNOWN",
            mp18_functional_per_task="UNKNOWN",mp20_functional_per_task="UNKNOWN",
            mp18_release_date="2018-06-01",mp20_release_date="UNKNOWN",
            row_root_cause="UNKNOWN_PER_TASK",admission="EXCLUDE_UNVERIFIED_CROSS_ARCHIVE_METHOD"
        ))
        raw.append(dict(material_id=mid, megnet_atoms=a["atoms"] if a else None, mp20_cif=r["frozen_CIF"]))
    with gzip.open(DATA/"audited_77_structure_pairs.jsonl.gz","wt") as stream:
        for r in raw:
            stream.write(json.dumps(r,allow_nan=False)+"\n")
    csv_save("provenance/audited_77_labels.csv",rows)
    csv_save("provenance/disputes_15.csv",[r for r in rows if r["over_0p10"]])
    save("provenance/audit_77_summary.json",dict(confirmed_labels=len(rows), geometry=Counter(r["structure_relation"] for r in rows),
         disputes=sum(r["over_0p10"] for r in rows),
         dispute_geometry=Counter(r["structure_relation"] for r in rows if r["over_0p10"]),
         nist_matches_published_to_2e_3=sum(r["mp18_archive_label_eV_atom"] is not None and
             abs(r["mp18_archive_label_eV_atom"]-r["alignn_published_label_eV_atom"])<=.002 for r in rows)))


def match_block(group):
    warnings.filterwarnings("ignore",module="pymatgen")
    phase, ref = group
    references = [(mid,source,Structure.from_dict(value)) for mid,source,value in ref]
    matcher=StructureMatcher(**TOLERANCE)
    observations = {}
    for mid,value in phase:
        s=Structure.from_dict(value["structure"])
        hits=[]
        unresolved=[]
        for known,scope,known_s in references:
            try:
                relation = e3(matcher,s,known_s)
            except (RuntimeError,ValueError,AssertionError) as error:
                unresolved.append((known,repr(error)))
                continue
            if relation!="DIFFERENT":
                hits.append([known,scope,relation])
        observations[mid]=dict(reference_candidates=len(references),hits=hits,errors=unresolved)
    return observations


def deoverlap(base,picks,validated,bank,quarantined,missing_ids):
    by_formula=defaultdict(list)
    for mid,r in validated.items():
        by_formula[composition_bin(r["formula"])].append((mid,r))
    blocks=[(v,bank.get(f,[])) for f,v in by_formula.items()]
    results={}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for o in pool.map(match_block,blocks,chunksize=1):
            results.update(o)
    official,_=official_ids()
    flags={}
    for mid in validated:
        r=results[mid]
        if mid in official:
            verdict="EXCLUDE_SAME_ID"
        elif r["hits"]:
            verdict="EXCLUDE_EXPOSURE_OR_DIRECTIONAL"
        elif r["errors"] or composition_bin(validated[mid]["formula"]) in quarantined:
            verdict="EXCLUDE_UNRESOLVED_REFERENCE"
        elif missing_ids:
            verdict="EXCLUDE_INCOMPLETE_ALIGNN_BANK"
        else:
            verdict="INDEPENDENT_KNOWN_BANK"
        flags[mid]=dict(r,verdict=verdict)
    return flags


def choose(base,picks,values,flags):
    matched = defaultdict(list)
    chosen=[]
    blocked=[]
    matcher=StructureMatcher(**TOLERANCE)

    def add(mid, role):
        if mid not in values or flags[mid]["verdict"]!="INDEPENDENT_KNOWN_BANK":
            return False
        group=values[mid]["formula"]
        if mid in [j for j,_ in matched[group]]:
            return True
        structure=Structure.from_dict(values[mid]["structure"])
        for other,obs in matched[group]:
            try:
                relation=e3(matcher,structure,obs)
            except (RuntimeError,ValueError,AssertionError) as error:
                relation="MATCHER_ERROR:"+str(error)
            if relation!="DIFFERENT":
                blocked.append(dict(material=mid,comparison=other,role=role,verdict=relation))
                return False
        matched[group].append((mid,structure))
        return True

    for mid in base:
        if add(mid,"D1"):
            chosen.append(mid)
        if len(chosen)==320:
            break
    selected={}
    for formula,keys in picks.items():
        eligible=sorted((x for x in keys if x in values and flags[x]["verdict"]=="INDEPENDENT_KNOWN_BANK"),
                        key=lambda x:(values[x]["label"],stable_id(x)))
        if len(eligible)<2:
            continue
        current=[]
        for seq in (eligible,list(reversed(eligible)),eligible):
            for x in seq:
                if x not in current and add(x,"D3"):
                    current.append(x)
                    break
        if len(current)<2 or max(values[x]["label"] for x in current)-min(values[x]["label"] for x in current)<.05:
            continue
        selected[formula]=current
        if len(selected)==60:
            break
    fields={r for seq in selected.values() for r in seq}
    save("manifests/P76R_evaluation_split.json",dict(
        primary_source="WBM final CSE + 2026-11-19 MP2020 formation-energy table",
        D1=chosen,D3=selected,D2=dict(project_test=119,external_mp20=1228,
            sha_source=str(P76/"evaluators/alignn_rows.jsonl"),scope="known-ID exclusion only"),
        evaluator_calibration_ids=[],ridge_baseline_train_source=str(P65/"p0_validation/local_training_and_calibration_manifest.csv"),
        generator_split_source=str(ROOT/"data/splits/split_manifest_v2.json"),
        duplicate_or_ambiguous_selection=blocked))
    records=[]
    for mid in sorted(set(chosen)|fields,key=stable_id):
        r=values[mid]
        records.append(dict(
            cohort="D1+D3" if mid in chosen and mid in fields else "D1" if mid in chosen else "D3",
            material=mid, formula=r["formula"], n=r["n"], source_line=r["source_line"], cse_entry_id=r["entry_id"],
            raw_CSE_row_sha256=r["raw_sha"], final_structure_sha256=r["structure_sha"], function=r["functional"],
            raw_task_id=r["raw_task_id"], potcars="|".join(r["potcars"]), uncorrected_eV=r["raw_eV"],
            elemental_ref_eV_cell=r["elemental_ref_eV_cell"], correction_eV_atom=r["correction"],
            source_eform_eV_atom=r["label"], recomputed_eform_eV_atom=r["formation_recomputed"],
            discrepancy_eV_atom=r["eform_delta_eV_atom"], admission=flags[mid]["verdict"]))
    csv_save("manifests/P76R_formation_energy_labels.csv",records)
    with (DATA/"evaluation_structures.jsonl").open("w") as stream:
        for row in records:
            r=values[row["material"]]
            enriched=dict(row,structure=r["structure"],provenance_policy=r["correction_policy"])
            stream.write(json.dumps(enriched,allow_nan=False)+"\n")
    return records


def main():
    warnings.filterwarnings("ignore",module="pymatgen")
    base, picks, values, checks = load_wbm_candidates()
    print("WBM numerical checks",Counter(checks.values()),"selected",len(values),flush=True)
    history=historical_panel()
    formulas={composition_bin(r["formula"]) for r in values.values()}
    bank, identity, old, bad=build_bank(formulas,history)
    save("provenance/alignn_exposure_bank_identity.json",identity)
    with gzip.open(DATA/"relevant_reference_bank.jsonl.gz","wt") as stream:
        for formula,entries in bank.items():
            for mid, scope, structure in entries:
                stream.write(json.dumps(dict(material=mid,scope=scope,formula=formula,structure=structure),allow_nan=False)+"\n")
    print("MP18 coverage",identity["rows_nist"],"missing",len(identity["missing_alignn_ids"]),
          "reference subset",identity["nist_relevant"],flush=True)
    audit_77(history,old)
    if identity["missing_alignn_ids"]:
        print("STOP complete official exposure bank not recovered",flush=True)
    flags=deoverlap(base,picks,values,bank,bad,identity["missing_alignn_ids"])
    save("provenance/wbm_candidate_geometry_ledger.json",flags)
    csv_save("provenance/wbm_preselection_ledger.csv",[dict(material=k,protocol=v,
          geometry=flags.get(k,{}).get("verdict","NOT_TESTED")) for k,v in checks.items()])
    records=choose(base,picks,values,flags)
    print("Cohorts",Counter(r["cohort"] for r in records),flush=True)


if __name__=="__main__":
    main()
