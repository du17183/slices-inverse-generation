"""Train/validation CIF qualification and frozen S0 edge confidence."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from adjacency import graph, original_controls, scales, threshold
from periodic_graph_validator import Graph, parse_text

from p18_common import HELD_GRID, OUT, TRAIN_GRID, keys, load_manifest, put, store_csv
from prepare_dataset import restore

CLASSES=("stable","critical","absent")


def classify_count(count,total):
    if count==total:
        return "stable"
    if count==0:
        return "absent"
    return "critical"


def decompose(s,expected,extended=False):
    radius,neighbors=scales(s)
    sets=[keys(graph(s,v)) for v in TRAIN_GRID]
    withheld=[keys(graph(s,v)) for v in HELD_GRID]
    external=[keys(graph(s,v)) for v in (.075,.35)] if extended else []
    edge_set=keys(expected)
    universe=edge_set|set().union(*sets,*withheld,*external)
    fixed=s.lattice.matrix
    x=np.asarray(s.frac_coords)
    universe |= {e for e,d in neighbors.items() if abs(d-threshold(max(radius[e[0]],radius[e[1]]),.2))<=.35}
    coordination=Counter()
    for i,j,_ in sets[2]:
        coordination[i]+=1
        coordination[j]+=1
    summary=[]
    uncertain=set()
    for edge in sorted(universe):
        i,j,n=edge
        d=float(np.linalg.norm((x[j]-x[i]+n)@fixed))
        r=float(max(radius[i],radius[j]))
        flags=[edge in pairs for pairs in sets]
        k=sum(flags)
        typ=classify_count(k,len(sets))
        held=sum(edge in pairs for pairs in withheld)
        margins=[min(10.,threshold(r,t))-d for t in TRAIN_GRID]
        narrow=bool(min(margins)<=0<max(margins))
        record=dict(i=i,j=j,periodic_image=n,target_edge=edge in edge_set,edge_class=typ,
                    persistence=k/len(sets),held_persistence=held/len(withheld),
                    reference_bits="".join(str(int(b)) for b in flags),
                    held_bits="".join(str(int(edge in z)) for z in withheld),
                    held_class=classify_count(held,len(withheld)),element_pair="-".join(sorted((expected.symbols[i],expected.symbols[j]))),
                    distance_A=d,MEFIR_max_A=r,margin_A_010=margins[0],margin_A_020=margins[2],margin_A_030=margins[-1],
                    threshold_shell=narrow,coord_i_at_020=coordination[i],coord_j_at_020=coordination[j])
        if extended:
            record["outer_bits"]="".join(str(int(edge in z)) for z in external)
        summary.append(record)
    formula={}
    for tol,detected in zip(TRAIN_GRID,sets,strict=True):
        model={e for e,d in neighbors.items() if d<10. and d<threshold(max(radius[e[0]],radius[e[1]]),tol)}
        formula[str(tol)]=len(model^detected)
    return summary,formula


def report_calibration(control_rows):
    summary={}
    for name in ("train","validation","heldout"):
        rows=[r for r in control_rows if r["split"]==name]
        groups={}
        for cl in CLASSES:
            active=[r for r in rows if r["edge_class"]==cl]
            same=sum(r["held_class"]==cl for r in active)
            retained=sum((r["outer_bits"]=="11" if cl=="stable" else r["outer_bits"]=="00") for r in active) if cl!="critical" else None
            groups[cl]=dict(n=len(active),held_same=same,held_agreement=same/len(active) if active else None,
                            outside_same=retained,outside_agreement=retained/len(active) if active and retained is not None else None)
        summary[name]=groups
    return summary


def worker(row):
    prefix={k:row[k] for k in ("candidate_id","source","subset","target_system")}
    try:
        structure=Structure.from_dict(json.loads((OUT/"fixed"/row["candidate_id"]/"S0.json").read_text()))
        expected=parse_text(row["text"])
        r,formula=decompose(structure,expected)
        return dict(**prefix,status="PASS",formula=formula),[dict(**prefix,**edge) for edge in r]
    except Exception as exc:
        return dict(**prefix,status="FAIL",error=f"{type(exc).__name__}: {exc}"),[]


def main():
    warnings.filterwarnings("ignore")
    manifest=load_manifest()
    control={x["candidate_id"]:x for x in manifest if x["subset"]=="control"}
    data=[]
    check=[]
    for row,s in original_controls():
        cid=row["candidate_id"]
        candidate=control[cid]
        source=parse_text(row["SLICES"])
        # Original CIF is the calibration unit. Its index/order can differ
        # from the reconstructed graph, so no target-edge labels are inferred.
        expected=Graph([site.specie.symbol for site in s],[])
        result,formula=decompose(s,expected,True)
        label=candidate["calibration_split"]
        data.extend(dict(candidate_id=cid,split=label,source="original_CIF",
                         target_system=candidate["target_system"],**r) for r in result)
        check.append(dict(candidate_id=cid,split=label,formula_mismatches=sum(formula.values()),n=len(result)))
    metrics=report_calibration(data)
    passed=all(r["formula_mismatches"]==0 for r in check) and all(
        metrics[sub][cl]["held_agreement"] is not None and metrics[sub][cl]["held_agreement"]>=.9
        for sub in ("train","validation") for cl in ("stable","absent"))
    store_csv(OUT/"control_calibration.csv",check)
    store_csv(OUT/"control_edge_persistence.csv",data)
    config=dict(status="PASS" if passed else "FAIL",reference_grid=TRAIN_GRID,held_grid=HELD_GRID,
                outside_control_grid=[.075,.35],rule={"stable":1.,"stable_absent":0.},metrics=metrics)
    put(OUT/"confidence_rule_registration.json",config)
    (OUT/"edge_maps").mkdir()
    records=[]
    edge_rows=[]
    with ProcessPoolExecutor(max_workers=10) as pool, (OUT/"C_progress.jsonl").open("x",buffering=1) as file:
        for i,(status,edges) in enumerate(pool.map(worker,manifest),1):
            name=status["candidate_id"]
            counts=Counter(r["edge_class"] for r in edges)
            put(OUT/"edge_maps"/(name+".json"),dict(status=status,edges=edges))
            records.append({**{k:v for k,v in status.items() if k!="formula"},**{tag:counts[tag] for tag in CLASSES},
                            "formula_mismatches":sum(status.get("formula",{}).values()) if edges else None})
            edge_rows.extend(edges)
            file.write(json.dumps(records[-1],allow_nan=False)+"\n")
            print(i,name,status["status"],counts,flush=True)
    store_csv(OUT/"edge_classification.csv",records)
    store_csv(OUT/"edge_persistence.csv",[{k:r[k] for k in ("candidate_id","source","subset","target_system","i","j","periodic_image",
              "target_edge","edge_class","persistence","held_persistence","reference_bits","held_bits","held_class")} for r in edge_rows])
    store_csv(OUT/"edge_margin.csv",edge_rows)
    print("Calibration",config["status"],"test edge rows",len(edge_rows),flush=True)


if __name__=="__main__":
    main()
