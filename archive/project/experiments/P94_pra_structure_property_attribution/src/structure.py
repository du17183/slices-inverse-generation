"""Read frozen structures and compare generated E2 and E3 catalogues across arms."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import inspect
import json
from pathlib import Path
import os
import warnings

import networkx as nx
from pymatgen.core import Composition, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import graph65
import reference65
from integrity import ARMS, EXP, HOME, SEEDS, dump, index, save_input_index, tracked, write_csv

P10=HOME.parents[2]/"experiments/20261121_compute-1_mattergpt_p10/src/voltage_graph.py"
P81=EXP/"P81_supervised_data_scaling/manifests/D20000_rows.json"
COMPARISONS=(("PRA","MLE"),("PRA-K2","K2"),("K2","MLE"),("PRA-K2","PRA"),("PRA","K2"),("PRA-K2","MLE"))


def size(n):
    return "≤4" if n<=4 else "5–8" if n<=8 else "≥9"


def frequency(n):
    return "0" if n==0 else "1–4" if n<5 else "≥5"


def extract_graph(row):
    try:
        g=graph65.graph(row["raw"])
    except (ValueError,AssertionError,IndexError,KeyError,TypeError) as exc:
        return None,repr(exc)
    return g,None


@lru_cache(maxsize=6000)
def endpoint(path):
    return Structure.from_dict(json.loads(Path(path).read_text()))


def relation(m,left,right):
    try:
        match,one=reference65.pair(m,endpoint(left["structure"]),endpoint(right["structure"]))
    except (ValueError,RuntimeError,IndexError,TypeError,ArithmeticError) as exc:
        return "ERROR "+repr(exc)
    return "EQUAL" if match else "ONE_DIRECTION" if one else "DIFFERENT"


def graph_relation(a,b):
    try:
        return graph65.equivalent(a,b).verdict
    except (ValueError,RuntimeError,ArithmeticError,IndexError,TypeError,KeyError) as exc:
        return "ERROR "+repr(exc)


def candidates(rows,graphs,typ):
    out=defaultdict(list)
    unparsed=set()
    for r in rows:
        if not r["reasonable"]:
            continue
        if typ=="E3" and r.get("unique"):
            out[r["formula"]].append(r)
        elif typ=="E2":
            g=graphs.get(r["id"])
            if g is None:
                unparsed.add(r["formula"])
            elif r["e2_group"]==r["index"]:
                out[g.bucket].append(r)
    return out,unparsed


def certificates(left,right,graphs,which):
    matcher=reference65.matcher()
    sets=[candidates(rows,graphs,which) for rows in (left,right)]
    details={}
    graph=nx.Graph()
    left_ids=[]
    for ix,(own,source) in enumerate(((left,right),(right,left))):
        other,bad=sets[1-ix]
        names={r["formula"] for r in source if r["reasonable"]}
        for r in own:
            if not r["reasonable"] or which=="E3" and not r.get("unique"):
                continue
            do_graph=graphs.get(r["id"])
            if which=="E2" and do_graph is not None and r["e2_group"]!=r["index"]:
                continue
            if which=="E2" and do_graph is None:
                if r["reasonable"] and r.get("unique"):
                    details[r["id"]]=dict(side=ix,id=r["id"],counterpart_type=which,outcome="UNRESOLVED_NO_GRAPH",
                        witnesses=[],uncertain=[],checks=0,formula=r["formula"],novel=bool(r.get("novel")))
                continue
            if r["id"] in details:
                continue
            eligible=other[r["formula"] if which=="E3" else do_graph.bucket]
            if ix==0:
                left_ids.append(r["id"])
            graph.add_node(r["id"])
            proven=[]
            unclear=[]
            for c in eligible:
                if ix==1:
                    d=details[c["id"]]
                    u=next((item[1] for item in d["uncertain"] if item[0]==r["id"]),None)
                    status="EQUAL" if r["id"] in d["witnesses"] else u or "DIFFERENT"
                else:
                    status=relation(matcher,r,c) if which=="E3" else graph_relation(do_graph,graphs[c["id"]])
                if status=="EQUAL":
                    proven.append(c["id"])
                    graph.add_edge(r["id"],c["id"])
                elif status!="DIFFERENT":
                    unclear.append((c["id"],status))
            if proven:
                outcome="MATCH"
            elif unclear or r["formula"] in bad:
                outcome="UNRESOLVED"
            elif r["formula"] not in names:
                outcome="OTHER_ARM_ABSENT_COMPOSITION"
            else:
                outcome="NO_MATCH"
            details[r["id"]]=dict(side=ix,id=r["id"],counterpart_type=which,outcome=outcome,witnesses=proven,
                                  uncertain=unclear,checks=len(eligible),formula=r["formula"],novel=bool(r.get("novel")))
    matched=nx.algorithms.bipartite.maximum_matching(graph,top_nodes=left_ids) if left_ids else {}
    return {"max_one_to_one": len(matched)//2,"counts":[Counter(q["outcome"] for q in details.values() if ix==q["side"]) for ix in (0,1)],
            "pairs":[(x,matched[x]) for x in left_ids if x in matched],"entries":list(details.values())}


def analyse(pair):
    key,cells=pair
    edition,seed=key
    warnings.filterwarnings("ignore",module="pymatgen")
    graphs={}
    shape={}
    composition=TRAIN
    for arm,c in cells.items():
        for r in c["rows"]:
            if not r["reasonable"]:
                continue
            g,err=extract_graph(r)
            stats=dict(cif_atoms=r["cif_natoms"],size_bin=size(r["cif_natoms"]),formula=r["formula"],
                 composition_arity=len(r["elements"]),arity_bin=str(len(r["elements"])) if len(r["elements"])<4 else "4+",
                 train_formula_n=composition[r["formula"]],train_formula_bin=frequency(composition[r["formula"]]),
                 raw_graph_nodes=r["nodes"],graph_error=err,parseable_graph=g is not None)
            if g is not None:
                graphs[r["id"]]=g
                stats.update(graph_nodes=len(g.symbols),graph_edges=len(g.edges),mean_degree=2*len(g.edges)/len(g.symbols),
                             max_degree=max(dict(graph_degree(g)).values()),axis_count=sum(any(t[k]!=0 for _,_,t in g.edges) for k in range(3)),
                             structural_events=len(g.symbols)+len(g.edges))
            shape[r["id"]]=stats
    for c in cells.values():
        entries=c["rows"]
        assert c["prior"]["graph"]["e2_parseable"]==sum(r["id"] in graphs for r in entries)
        assert c["prior"]["graph"]["e2_unique"]==sum(
            r["id"] in graphs and r["e2_group"]==r["index"] for r in entries)
    pairs={}
    plans=COMPARISONS if edition==93 else (("PRA","MLE"),("PRA","K2"),("K2","MLE"))
    for a,b in plans:
        left,right=(cells[z]["rows"] for z in (a,b))
        item={kind:certificates(left,right,graphs,kind) for kind in ("E3","E2")}
        e2={r["id"]:r for r in item["E2"]["entries"]}
        byid={r["id"]:r for r in left+right}
        for entry in item["E3"]["entries"]:
            rid=entry["id"]
            out=entry["outcome"]
            status=None
            if out=="MATCH":
                different=sum(byid[w]["raw"]!=byid[rid]["raw"] for w in entry["witnesses"])
                status="DIRECT_E3_DIFFERENT_SLICES" if different else "DIRECT_E3_SAME_SLICES"
            elif out=="OTHER_ARM_ABSENT_COMPOSITION":
                status="NEW_COMPOSITION_TO_OTHER_ARM"
            elif out=="NO_MATCH":
                gr=graphs.get(rid)
                other=right if entry["side"]==0 else left
                if gr is not None:
                    reps,unknown=candidates(other,graphs,"E2")
                    graph_hits=[(x["id"],graph_relation(gr,graphs[x["id"]])) for x in reps[gr.bucket]]
                    entry["E2_checks"]=graph_hits
                    if any(answer=="EQUAL" for _,answer in graph_hits):
                        status="NEW_E3_WITH_SHARED_E2"
                    elif any(answer!="DIFFERENT" for _,answer in graph_hits) or entry["formula"] in unknown:
                        status="E2_UNRESOLVED_FOR_NEW_E3"
                    else:
                        status="NEW_E2_AND_E3_AMONG_CERTIFIED"
                else:
                    status="E2_UNAVAILABLE_FOR_NEW_E3"
            else:
                status="E3_UNRESOLVED"
            entry["structural_category"]=status
        item["E3"]["category_counts"]=[Counter(q["structural_category"] for q in item["E3"]["entries"] if q["side"]==ix) for ix in (0,1)]
        pairs[f"{a}-{b}"]=item
        print("MATCH",edition,seed,a,b,item["E3"]["max_one_to_one"],item["E2"]["max_one_to_one"],flush=True)
    return f"{edition}/{seed}",dict(shape=shape,comparisons=pairs)


def graph_degree(g):
    count=Counter({i:0 for i in range(len(g.symbols))})
    for i,j,_ in g.edges:
        count[i]+=1
        count[j]+=1
    return count.items()


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    index()
    global TRAIN
    z=json.loads(tracked(P81))
    assert len(z)==20000
    TRAIN=Counter(Composition(row["composition"]).reduced_formula for row in z)
    for p in (Path(graph65.__file__),Path(reference65.__file__),P10,Path(inspect.getfile(StructureMatcher))):
        if p.is_file():
            tracked(p)
    assert P10.is_file(),P10
    by=defaultdict(dict)
    for c in json.loads((HOME/"manifests/endpoint_audit.json").read_text()):
        if c["arm_code"] in ARMS:
            by[c["edition"],c["seed"]][c["arm_code"]]=c
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=dict(pool.map(analyse,sorted(by.items())))
    dump(HOME/"manifests/structure_certificates.json",result)
    save_input_index(HOME/"manifests/P94_structure_inputs.csv")
    print("STRUCTURE COMPLETE",len(result),flush=True)


if __name__=="__main__":
    main()
