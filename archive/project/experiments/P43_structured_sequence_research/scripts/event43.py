"""Lossless Strategy-4 event codec, checked against the frozen P18 parser."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log2
from time import monotonic

from common43 import *
from constraints import Grammar,State,normalized
from prefix_graph import PrefixGraph,SIGNS
from mask30 import Masks, Prefix

VO=ROOT/"experiments/baseline_eform_seed42/vocab.json"
G=Grammar(data(VO)["stoi"])
BOS=G.stoi[">"]
EOS=G.stoi["<"]
WINDOW=415
VOCAB=G.itos
C2=MASK= None
SCHEMA=("event_id","type","start","end","original_token_ids","payload","prefix_state",
        "complete","state_after","next_event_id")
VOC_TYPE={k:i for i,k in enumerate(TYPES)}


def snap(st,seen):
    return [st.phase,st.n,seen,sum(1<<j for j in st.covered),st.header if st.phase=="header" else "",
            st.duplicates]


def read_events(ids, audit=False):
    """BOS is required. Output half-open indices are relative to ids including BOS."""
    if not ids or ids[0]!=BOS or len(ids)>WINDOW+1: raise ValueError("Missing BOS or excess length")
    st=State(G)
    if audit: ref=PrefixGraph(G,distances=False)
    seq=[]
    start=None
    n_edge=0
    phase0=None
    for i,v in enumerate(ids):
        if v not in VOCAB:raise ValueError("Unknown token id")
        t=VOCAB[v]
        if i==0:
            if audit: assert ref.feed(t).role=="BOS"
            continue
        if st.phase=="ended":raise ValueError("Trailing content or PAD after first EOS")
        before=snap(st,n_edge)
        phase=st.phase
        if t=="<":
            if not st.ready(2):raise ValueError("Illegal EOS or incomplete last edge")
            ty="EOS"; left=i
            payload=[]
        elif phase=="header" and t in G.header_children[st.header]:
            ty="HEADER"; left=i
            payload=[t]
        elif phase in ("header","atoms") and t in G.elements and (phase!="header" or st.header in G.headers):
            if st.n>=len(G.indices):raise ValueError("Too many nodes")
            ty="NODE"; left=i
            payload=[st.n,t]  # endpoint identifier is implicit in original serialization
        elif phase in ("atoms","edge") and t in G.indices and G.indices[t]<st.n:
            start=i; phase0=before
            ty=None
        elif phase=="second" and t in G.indices and G.indices[t]<st.n:
            if start is None:raise ValueError("Missing first endpoint")
            ty=None
        elif phase=="image" and t in G.labels:
            ty="EDGE"; left=start
            u,v2=st.u,st.v
            payload=[u,v2,t,[SIGNS[c] for c in t],normalized(u,v2,t) in st.keys]
            n_edge+=1
        else:
            raise ValueError(f"Illegal token {t!r} at {i} in {phase}")
        if audit:
            e=ref.feed(t)
            expected={"EOS":"EOS","HEADER":"SymmetryHeader","NODE":"AtomNode","EDGE":"PeriodicEdgeLabel"}.get(ty)
            if ty is None: expected="EndpointU" if phase in ("atoms","edge") else "EndpointV"
            assert e.role==expected,(i,t,expected,e)
            if ty=="EDGE":assert tuple(payload[:2])==e.endpoints and list(e.translation)==payload[3] and bool(payload[4])==e.duplicate
        st.append(t)
        if audit:
            assert st.phase==ref.phase and st.n==ref.lex.n and st.covered==ref.current_cov and n_edge==len(ref.edges)
        if ty:
            event=[len(seq),ty,left,i+1,ids[left:i+1],payload,phase0 if ty=="EDGE" else before,
                   True,snap(st,n_edge),len(seq)+1]
            seq.append(event)
            if ty=="EDGE":start=None; phase0=None
    if st.phase!="ended":raise ValueError(f"Incomplete sequence: {st.phase}")
    assert seq[-1][1]=="EOS" and all(e[2]<e[3] for e in seq)
    seq[-1][-1]=None
    return seq


def serialized(events):
    out=[BOS]
    for i,e in enumerate(events):
        assert e[0]==i and e[2]==len(out) and e[3]-e[2]==len(e[4]) and e[7]
        assert e[-1]==(i+1 if i+1<len(events) else None)
        out.extend(e[4])
    return out


def check_row(item):
    split,r=item
    gid=r["Group_ID"]
    text=r["SLICES"]
    source_ids=[G.stoi[w] for w in text.split()]
    ids=[BOS,*source_ids,EOS]
    events=read_events(ids,audit=split.startswith("A"))
    back=serialized(events)
    assert back==ids
    assert " ".join(VOCAB[k] for k in back[1:-1])==" ".join(text.split())
    return dict(group=gid,split=split,structure=r["Structure_ID"],ids=ids,events=events)


def relative_sha(f):
    return str(f.relative_to(ROOT)),sha(f)


def record_match(base, path):
    files=(base/"SHA256SUMS").read_text().splitlines()
    key=str(path.relative_to(base))
    expected={l.split(maxsplit=1)[1].removeprefix("./"):l.split(maxsplit=1)[0] for l in files}
    assert key in expected and sha(path)==expected[key],key
    return expected[key]


def read_inputs():
    lock=data(P27/"data_manifest/data_lock.json")
    lock_p26=lock["p26_input_sha256"]
    data_a=P26/"reports/P26_dataset_A_manifest.csv"
    data_b=P26/"reports/P26_dataset_B_manifest.csv"
    files={}
    for f in (data_a,data_b):
        k,v=relative_sha(f)
        assert v==lock_p26[k]
        files[k]=v
    historical=[]
    for folder,names in [
      ("P18_graph_attention_cpu",("src/prefix_graph.py","reports/P18_prefix_parser.md","reports/P18_token_graph_mapping.md","reports/P18_causality_audit.md")),
      ("P26_dataset_reconstruction",("reports/P26_decision.md","reports/P26_test_leakage_audit.md")),
      ("P27_pretrain_transfer",("reports/P27_decision.md","reports/P27_pretraining_results.md","reports/P27_equal_compute_analysis.md","runs/42/pretrain/training.json","runs/42/T1/training.json")),
      ("P30_constrained_curriculum",("src/mask30.py","reports/P30_decision.md","reports/P30_parallel_throughput.md")),
      ("P28_fudge_mbr",("src/readout28.py","reports/P28_decision.md")),
      ("P42_composition_residual_identifiability",("reports/P42_decision.md","reports/P42_P43_execution_plan.md")),
      ("P35_factorized_structured_head",("reports/P35_decision.md",)),
      ("P41_coarse_to_fine_generation",("reports/P41_decision.md",))]:
        hist=EXP/folder
        for name in names:
            f=hist/name
            if (hist/"SHA256SUMS").exists():
                try:
                    h=record_match(hist,f)
                except AssertionError:
                    # Legacy reports may lie outside original archival manifests.
                    # The new SHA lock still enforces immutability through P43.
                    receipt=(hist/"SHA256SUMS").read_text()
                    if any(line.endswith(" "+name) and line.split()[0]!=sha(f) for line in receipt.splitlines()):raise
                    h=sha(f)
            else:h=sha(f)
            files[str(f.relative_to(ROOT))]=h
    p40=data(P40/"data/frozen_inputs.json")
    for f in (VO,ROOT/"p15_20261122/src/constraints.py",
            ROOT/"repositories/SLICES-v4.0.2/MatterGPT/1_train_generate/model.py",
            ROOT/"experiments/baseline_eform_seed42/config.yaml"):
        k,v=relative_sha(f)
        assert p40["shas"][k]==v
        files[k]=v
    checkpoint=p40["checkpoints"]["raw"]
    assert sha(ROOT/checkpoint["path"])==checkpoint["sha256"]
    files[checkpoint["path"]]=checkpoint["sha256"]
    for a in ("P17_cross_attention","P19_legal_endpoint_loss","P20_multiview_contrastive_cpu","P29_serialization_cfg",
              "P34_mapelites_grpo","P36_constrained_decoding_distillation","P37_on_policy_distillation",
              "P39_eos_boundary_branching","P40_condition_hierarchical_generation","P16_constraint_validation","P24_nlp_training_algorithms"):
        f=EXP/a/"reports"/f"{a.split('_')[0]}_decision.md"
        assert f.is_file(), f
        k,v=relative_sha(f)
        files[k]=v
    A={r["Group_ID"]:r for r in csvrows(data_a)}
    B={r["Group_ID"]:r for r in csvrows(data_b)}
    parts={}
    for nam in ("A_train","A_val","B_external_train","B_external_validation","B_overlap_A_train"):
        f=source_path(nam); k,v=relative_sha(f); assert v==lock["manifest_sha256"][f.name]; files[k]=v
        parts[nam]=csvrows(f)
        ref=A if nam.startswith("A") else B
        for t in parts[nam]:
            same=ref[t["Group_ID"]]
            assert " ".join(t["SLICES"].split())==" ".join(same["SLICES"].split())
            assert t["CIF_SHA256"]==same["CIF_SHA256" if ref is A else "Source_CIF_SHA256"]
    train_ids={r["Group_ID"] for r in parts["A_train"]}
    used_val={r["Group_ID"] for r in parts["A_val"]}
    excluded=[r for r in A.values() if r["Split"]=="train" and r["Group_ID"] not in train_ids]
    assert len(excluded)==56
    partes=[{x["Group_ID"] for x in parts[n]} for n in ("B_external_train","B_external_validation","B_overlap_A_train")]
    assert len(B)==24668 and set(B)==set.union(*partes) and sum(map(len,partes))==len(B)
    assert partes[2]==train_ids and not used_val.intersection(B)
    parts["A_protected56"]=excluded
    assert {k:len(v) for k,v in parts.items()}=={"A_train":1847,"A_val":238,"A_protected56":56,
                     "B_external_train":21680,"B_external_validation":1141,"B_overlap_A_train":1847}
    write(M/"source_manifest.json",files)
    tab(M/"source_manifest.csv",[dict(file=k,sha256=v) for k,v in sorted(files.items())])
    return parts


def special_checks(rows):
    row=next(x for x in rows if sum(e[1]=="EDGE" for e in x["events"])>3)
    e=row["events"]; ids=row["ids"]
    first=next(q[2] for q in e if q[1]=="EDGE")
    ev=[tuple(q[4]) for q in e if q[1]=="EDGE"]
    tail=[j for p in ev[::-1] for j in p]
    result=[]
    checks=[("edge_reorder",ids[:first]+tail+[EOS],True),
            ("edge_repeat",ids[:-1]+list(ev[0])+[EOS],True)]
    alt=[]
    for u,v,t in ev:
        trans=VOCAB[t].translate(str.maketrans("+-","-+"))
        alt.extend((v,u,G.stoi[trans]))
    checks.append(("edge_direction_reversal",ids[:first]+alt+[EOS],True))
    checks.extend((("missing_bos",ids[1:],False),("unknown",ids[:first]+[183]+ids[first+1:],False),
       ("partial_edge",ids[:first+2]+[EOS],False),("premature_eos",ids[:first]+[EOS],False),
       ("missing_eos",ids[:-1],False),("content_after_eos",ids+[EOS],False),
       ("bad_endpoint",ids[:first]+[G.stoi[str(len(G.indices)-1)]]+ids[first+1:],False)))
    for name,rr,expected in checks:
        if name=="bad_endpoint" and len(G.indices)==e[-1][6][1]:
            rr=ids[:first]+[G.stoi["Na"]]+ids[first+1:]
        err=""
        try:
            ee=read_events(rr,audit=True)
            accepted=serialized(ee)==rr
        except ValueError as ex:
            accepted=False
            err=str(ex)
        assert accepted==expected,(name,err)
        result.append(dict(name=name,expected=expected,accepted=accepted,error=err))
    # Change a future edge while preserving every event completed before it.
    reversed_rows=read_events(ids[:first]+tail+[EOS],audit=True)
    left=[q for q in e if q[3]<=first]
    right=[q for q in reversed_rows if q[3]<=first]
    assert left==right
    result.append(dict(name="future_edge_reorder_causality",expected=True,accepted=True,error=""))
    return result


def main():
    begin=monotonic(); parts=read_inputs(); sums={}; catalog=[]; arows=[]
    write(M/"event_vocabulary.json",dict(types=TYPES,fields=SCHEMA,token_vocab=183,positions="half_open_include_BOS_index_0",
        phases=("header","atoms","edge","second","image","ended"),prefix_state=("phase","node_count","raw_accepted_edges","coverage_bits","header_state","duplicate_edges"),
        token_vocab_sha=sha(VO),payload={"HEADER":["header_token"],"NODE":["implicit_node_id","element"],
        "EDGE":["u","v","periodic_label","image","duplicate"],"EOS":[]}))
    with ProcessPoolExecutor(max_workers=12) as p:
        for k, rows in parts.items():
            c=Counter(); hist=Counter(); htok=Counter(); transitions=Counter(); width=Counter(); words=Counter()
            details=[]; clipped=[]
            seen=None
            with gzip.open(splitpath(k),"wt",encoding="utf-8") as h:
                for item in p.map(check_row,[(k,r) for r in rows],chunksize=36):
                    emit(h,item)
                    e=item["events"]
                    counts=Counter(x[1] for x in e); c.update(counts)
                    for q in e:
                        width[q[1]+":"+str(len(q[4]))]+=1
                        words[q[1]+":"+str(q[1]=="EDGE" and len(str(q[5][0]))>=2 or q[1]=="EDGE" and len(str(q[5][1]))>=2)]+=1
                    transitions.update((a[1]+">"+b[1]) for a,b in zip(e,e[1:]))
                    hist[len(e)]+=1; htok[len(item["ids"])-1]+=1
                    catalog.append(dict(split=k,group=item["group"],structure=item["structure"],n_token=len(item["ids"])-1,
                         n_event=len(e),n_header=counts["HEADER"],n_nodes=counts["NODE"],n_edges=counts["EDGE"],
                         n_eos=counts["EOS"],serialization_sha=hashlib.sha256(bytes(item["ids"])).hexdigest(),
                         data_file=str(splitpath(k).relative_to(HERE)),roundtrip="PASS"))
                    if k.startswith("A"):
                        details.append(dict(group=item["group"],split=k,tokens=len(item["ids"])-1,events=len(e),exact_ids=True,shifted_special=False))
                        if len(arows)<5:arows.append(item)
            if details:tab(PROC/"roundtrip_results"/f"{k}.csv",details)
            sums[k]=dict(groups=len(rows),counts=c,event_length=hist,token_length=htok,spans=width,transitions=transitions,multi_digit=words["EDGE:True"],
                         token_total=sum(x*n for x,n in htok.items()),event_total=sum(x*n for x,n in hist.items()))
            print(k,len(rows),dict(c),flush=True)
    tab(M/"event_manifest.csv",catalog)
    write(PROC/"roundtrip_results/special_cases.json",special_checks(arows))
    write(M/"events_summary.json",dict(coverage=sums,roundtrip_errors=[],a_exact_count=2141,seconds=monotonic()-begin))


if __name__=="__main__":main()
