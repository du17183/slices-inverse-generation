"""Compare immutable training labels with both parsers and re-encoded CIFs."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
import warnings

from common41 import *
from constraints import Grammar
from prefix_graph import PrefixGraph
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES

os.environ["CUDA_VISIBLE_DEVICES"] = ""
LOCK = load(P40/"data/frozen_inputs.json")
DIRECTORY = P27/"data_manifest"
P40_LABELS = P40/"data/data_features.csv"
SOURCE = P26/"reports/P26_dataset_A_manifest.csv"
G = Grammar(load(VOCAB_PATH)["stoi"])
NATIVE = None


def replicate(item):
    row,s,known = item
    warnings.filterwarnings("ignore")
    global NATIVE
    if NATIVE is None:
        NATIVE = SLICES(graph_method="econnn",relax_model="none")
    in_words=row["SLICES"].split()
    graph=PrefixGraph(G,distances=False)
    for token in in_words:
        event=graph.feed(token)
        assert event.role!="invalid",(row["Group_ID"],token)
    assert graph.phase=="edge" and graph.c2_eos, row["Group_ID"]
    assert graph.feed("<").role=="EOS" and graph.phase=="ended", row["Group_ID"]
    a=graph_counts(graph.symbols,graph.edges)
    j,k=buckets(a["n"],a["density"])
    assert len(in_words)==sum(q.role=="SymmetryHeader" for q in graph.entities)+a["n"]+3*a["edge_raw"]
    assert (row["Crystal_System"],a["n"],a["edge_raw"],int(j),int(k),len(in_words)) == (
        known["system"],int(known["node"]),int(known["edge"]),int(known["n_bin"]),int(known["edge_bin"]),int(known["length"]))
    assert float(known["energy"])==float(row["Energy"])
    NATIVE.from_SLICES(row["SLICES"],strategy=4,fix_duplicate_edge=False)
    ns=[Element.from_Z(int(z)).symbol for z in NATIVE.atom_types]
    raw=[(int(u),int(v),tuple(t)) for (u,v),t in zip(NATIVE.edge_indices,NATIVE.to_jimages,strict=True)]
    assert ns==graph.symbols
    assert raw==[(u,v,tuple(SIGNS[c] for c in t)) for u,v,t in graph.edges]
    native_unique = a["edge_native_unique"]
    NATIVE.from_SLICES(row["SLICES"],strategy=4,fix_duplicate_edge=True)
    assert len(NATIVE.edge_indices)==native_unique
    assert all(np.isfinite([float(row["Energy"]),a["density"]]))
    # Independent count route using the original structure's geometry and native EconNN.
    err=""
    structural={k:None for k in a}
    geo_n=None
    layer=None
    delta_max=None
    exact=False
    original_counts=False
    comp_agree=False
    crystal_system_cif=None
    native_roundtrip=False
    try:
        structure=Structure.from_str(s["CIF"],fmt="cif")
        geo_n=len(structure)
        crystal_system_cif=SpacegroupAnalyzer(structure).get_crystal_system()
        atoms,indices,translations,group=NATIVE.structure2crystal_graph_rep(structure)
        elems=[Element.from_Z(int(z)).symbol for z in atoms]
        edges=[(int(u),int(v),tuple(int(x) for x in t)) for (u,v),t in zip(indices,translations,strict=True)]
        structural=graph_counts(elems,edges)
        delta_max=max((max(map(abs, t)) for _,_,t in edges),default=0)
        original_counts=len(elems)==geo_n
        comp_agree=Counter(elems)==Counter(ns)
        exact=(a["n"],a["edge_raw"])==(structural["n"],structural["edge_raw"])
        if delta_max<=1 and group and edges:
            enc=NATIVE.get_slices_by_strategy(4,elems,indices,translations,group)
            NATIVE.from_SLICES(enc,strategy=4,fix_duplicate_edge=False)
            new=[(int(u),int(v),tuple(t)) for (u,v),t in zip(NATIVE.edge_indices,NATIVE.to_jimages,strict=True)]
            native_roundtrip=structural==graph_counts(elems,new)
        if exact:
            layer="EXACT_COUNTS"
        elif a["n"]!=structural["n"]:
            layer="CELL_REPRESENTATION" if geo_n!=len(elems) else "NODE_COUNT_MISMATCH_UNRESOLVED"
        elif a["edge_unique"]==structural["edge_unique"]:
            layer="RAW_ONLY_UNIQUE_COUNT_MATCHES"
        elif delta_max>1:
            layer="CIF_NONUNIT_TRANSLATIONS"
        else:
            layer="NEIGHBOR_GRAPH_COUNT_MISMATCH_UNRESOLVED"
    except Exception as e:
        layer="CIF_OR_CODEC_ERROR"
        err=f"{type(e).__name__}: {e}"
    # Deterministic reindexing including edge orientation tests the count contract.
    rs=np.random.default_rng(41032+int(row["Group_ID"].split("_")[-1]))
    perm=rs.permutation(a["n"])
    symbols=[None]*a["n"]
    for old,now in enumerate(perm): symbols[now]=ns[old]
    transformed=[(int(perm[v]),int(perm[u]),tuple(-x for x in t)) for u,v,t in reversed(raw)]
    b=graph_counts(symbols,transformed)
    invariant=all(a[key]==b[key] for key in a if key!="edge_native_unique")
    return dict(group=row["Group_ID"], split=known["split"], eform=float(row["Energy"]),system=row["Crystal_System"],
       formula=s["Composition"],element_counts=json.dumps(Counter(ns),sort_keys=True),length=len(in_words),
       header_length=len(in_words)-a["n"]-3*a["edge_raw"],n_bin=j,d_bin=k,cif_sha=row["CIF_SHA256"],
       **a,**{f"cif_{k}":v for k,v in structural.items()},cif_as_read_nodes=geo_n,cif_system=crystal_system_cif,
       cif_composition_same_node_multiset=comp_agree,cif_same_cell_node_count=original_counts,cif_max_abs_image=delta_max,
       cif_encode_parse_count_roundtrip=native_roundtrip,parity=layer,exact_counts=exact,
       invariance=invariant,error=err)


def verify_inputs():
    current={**LOCK["shas"], **{v["path"]:v["sha256"] for v in LOCK["checkpoints"].values()}}
    assert all(sha(ROOT/p)==expected for p,expected in current.items())
    archive=(P40/"SHA256SUMS").read_text().splitlines()
    extra=["data/data_features.csv","data/generation_response.json","data/condition_data_analysis.json",
           "reports/P40_decision.md","reports/P40_condition_path_audit.md","reports/P40_counterfactual_condition_analysis.md",
           "reports/P40_condition_data_audit.md","reports/P40_architecture_proposals.md",
           "reports/P40_hierarchical_generation_survey.md","reports/P40_P41_execution_plan.md"]
    listed={name:h for h,name in (line.split(maxsplit=1) for line in archive)}
    for name in extra:
        assert sha(P40/name)==listed[name]
        current[str((P40/name).relative_to(ROOT))]=listed[name]
    paths=[P30A/"runs/C2/outcomes.json",*sorted(P30B.glob("curriculum/runs/*/S*/evaluation/outcomes.json")),
           P30B/"reports/P30_diversity_analysis.md",P30B/"reports/P30_decision.md",P30B/"reports/P30_parallel_throughput.md",
           EXP/"P16_constraint_validation/reports/P16_decision.md",EXP/"P28_fudge_mbr/reports/P28_decision.md",
           P26/"reports/P26_data_provenance.md",P26/"data/matches_original_frozen.csv"]
    for p in paths:
        base=next(parent for parent in p.parents if parent.parent==EXP)
        archive=base/"SHA256SUMS"
        rel=str(p.relative_to(base))
        prev=None
        if archive.is_file():
            prev=next((h for h,n in (l.split(maxsplit=1) for l in archive.read_text().splitlines())
                      if n.removeprefix("./")==rel),None)
        digest=sha(p)
        if prev is not None: assert digest==prev,p
        current[str(p.relative_to(ROOT))]=digest
    dump(DATA/"input_sha256.json",current)
    assets={p:current[p] for p in current if p.endswith(("mask30.py","constraints.py","readout28.py","baseline.pt"))}
    dump(HERE/"config/c2_and_weight_lock.json",assets)


def main():
    verify_inputs()
    p40={r["group"]:r for r in read_csv(P40_LABELS)}
    src={}
    protected=set()
    for item in read_csv(SOURCE):
        if item["Split"]=="test":
            protected.add(item["Group_ID"])
        else:
            src[item["Group_ID"]]=item
    train, val=(read_csv(DIRECTORY/f"A_{mode}.csv") for mode in ("train","val"))
    assert len(train)==1847 and len(val)==238
    assert len({r["Group_ID"] for r in train+val})==len({r["CIF_SHA256"] for r in train+val})==2085
    assert not protected.intersection(r["Group_ID"] for r in train+val)
    tasks=[]
    for r in train+val:
        gid=r["Group_ID"]
        item=src[gid]
        assert r["CIF_SHA256"]==item["CIF_SHA256"]==hashlib.sha256(item["CIF"].encode()).hexdigest(),gid
        assert item["SLICES"].strip()==r["SLICES"].strip()
        tasks.append((r,item,p40[gid]))
    with ProcessPoolExecutor(max_workers=16) as cpu:
        results=list(cpu.map(replicate,tasks,chunksize=10))
    write_csv(DATA/"structural_plan_labels.csv",results)
    write_csv(DATA/"crystal_group_manifest.csv",[{k:r[k] for k in ("group","split","cif_sha","formula","system")} for r in results])
    missing=[r for r in results if not r["exact_counts"]]
    if missing: write_csv(DATA/"cif_count_discrepancies.csv",missing)
    summary=dict(n=len(results),train=len(train),validation=len(val),test_identity_count=len(protected),p40_exact=len(results),
                 parity=Counter(r["parity"] for r in results),cif_reencode_count_parity=sum(r["exact_counts"] for r in results),
                 cif_count_roundtrip=sum(r["cif_encode_parse_count_roundtrip"] for r in results),
                 with_raw_duplicate=sum(r["edge_raw"]>r["edge_unique"] for r in results),
                 rows_with_self_loop=sum(r["raw_self_loops"]>0 for r in results),
                 rows_with_periodic_parallel_pair=sum(r["periodic_parallel_pairs"]>0 for r in results),
                 invariance=sum(r["invariance"] for r in results),legacy_native_self_reverse_disagree=sum(r["edge_native_unique"]!=r["edge_unique"] for r in results),
                 train_length_cutoffs=np.quantile([r["length"] for r in results if r["split"]=="train"],[.33,.67,.80]).tolist())
    summary["gate"]=summary["cif_reencode_count_parity"]/len(results)>=.95 and summary["invariance"]==len(results)
    dump(DATA/"label_audit.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
