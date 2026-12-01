"""Screen pilot Alexandria geometries against local A/B without assigning splits."""
from collections import Counter,defaultdict

from io26 import FROZEN,HERE,MP,load,rows,csv_out,json_out
from structures26 import molecule,composition_key,comparator,pair
from pymatgen.core import Composition


def main():
    probe=rows(HERE/"data/alexandria_pbe_proof.csv")
    a=rows(HERE/"reports/P26_dataset_A_manifest.csv")
    b=rows(HERE/"reports/P26_dataset_B_manifest.csv")
    keys={composition_key(Composition(r["Composition"])) for r in probe}
    raw=load(FROZEN/"raw/cifs_filtered.json")
    train=rows(MP/"train.csv")
    indexed=defaultdict(list)
    for r in a:
        k=composition_key(Composition(r["Composition"]))
        if k in keys:
            indexed[k].append((r["Structure_ID"],r["Split"],molecule(r["CIF"])))
    for r in b:
        if r["Structure_ID"].startswith("F:"):
            continue
        k=composition_key(Composition(r["Composition"]))
        if k in keys:
            cif=train[int(r["Source_Row_0Based"])]["cif"]
            indexed[k].append((r["Structure_ID"],"B-train",molecule(cif)))
    checked=[]
    stats=Counter()
    matcher=comparator()
    for r in probe:
        s=molecule(r["CIF"])
        options=indexed[composition_key(s.composition)]
        overlap=[]
        for name,tag,other in options:
            verdict=pair(matcher,s,other)
            stats["total_comparisons"]+=1
            if verdict!="DISTINCT":
                overlap.append(f"{name}:{tag}:{verdict}")
                stats[f"{tag}_{verdict}"]+=1
        valid=r["Provisional_Structure_Check"]=="True"
        stats["candidate_without_local_overlap"]+=valid and not overlap
        stats["flagged_rows"]+=bool(overlap)
        checked.append(dict(id=r["Structure_ID"],same_composition_candidates=len(options),
              overlap="|".join(overlap),provisional_not_in_local_scope=valid and not overlap))
    csv_out("data/alexandria_against_local.csv",checked)
    json_out("data/alexandria_against_local_summary.json",dict(stats))


if __name__=="__main__":
    main()
