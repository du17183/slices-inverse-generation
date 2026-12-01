"""Recover observed event failures and matched RNG divergence. Gold roll-ins are unavailable."""
from collections import Counter,defaultdict
import time
import numpy as np

from common103 import *
from constraints import Grammar
from mask30 import Masks,Prefix


def historical():
    for r in rows(auth(96,"data/P96_historical_8100_results.csv")):
        if r["edition"]!="93":continue
        f=Path(r["source_worker_receipt"])
        g=read(f)
        assert g["sample_id"]==r["id"] and digest(g["slices"])==r["input_sha256"]
        yield "P93",g,r["status"],truth(r["native"]),str(f)


def latest():
    for f in sorted((P[101]/"data/analysis").glob("*_requests.json")):
        case=f.name.removesuffix("_requests.json")
        receipts={r["sample_id"]:r for r in read(auth(101,str(f.relative_to(P[101]))))}
        for packet in sorted((P[101]/"generated"/case).glob("block_*.json")):
            data=read(auth(101,str(packet.relative_to(P[101]))))
            for g in data["records"]:
                r=receipts[g["sample_id"]]
                assert g["request_id"]==r["request_id"] and digest(g["slices"])==r["input_sha256"]
                yield "P101",g,r["status"],r["graph_native"],str(packet)


def check(grammar,masker,g):
    tokens=g["token_ids"]
    assert len(tokens)==415 and g["arm"]=="C2",g["sample_id"]
    st=Prefix(grammar)
    first_mask_bad=None
    first_node_bad=None
    dead=None
    first_header_or_grammar_invalid=None
    first_eos=None
    eos_coverage=None
    phases=[]
    for i,x in enumerate(tokens):
        word=grammar.itos[x]
        legal=masker.allowed_ids(st,415-i)
        active=st.phase
        phases.append(active)
        if x not in legal:
            if not legal:
                if dead is None:dead=i
            elif first_mask_bad is None:
                first_mask_bad=i
        if first_node_bad is None and word in grammar.indices and active in ("atoms","edge","second") and grammar.indices[word]>=st.n:
            first_node_bad=i
        if word=="<":
            first_eos=i
            eos_coverage=(active=="edge" and len(st.covered)==st.n)
            break
        st.append(word)
        if st.phase=="unknown" and first_header_or_grammar_invalid is None:
            first_header_or_grammar_invalid=i
    assert first_eos==g["first_eos"]
    return dict(first_mask_invalid=first_mask_bad,first_unaddressable_node=first_node_bad,first_dead_prefix=dead,
        first_grammar_invalid=first_header_or_grammar_invalid,first_eos=first_eos,complete_eos=eos_coverage,
        observed_prefix_len=len(phases),full_node_coverage=st.n>0 and len(st.covered)==st.n,
        sequence_length_without_eos=g["content_tokens"],masked_steps=g["masked_steps"],
        masked_raw_argmax=g["changed_top_choice"],propagation="NOT_IDENTIFIABLE",
        actual_prefix_loss="NOT_AVAILABLE"),phases


def main():
    begin=time.monotonic()
    vocab=read(auth(100,"manifests/vocabulary.json"))
    grammar=Grammar(vocab)
    masker=Masks(grammar)
    out=[]
    pair=defaultdict(dict)
    for cohort,g,status,native,path in (*historical(),*latest()):
        m,ph=check(grammar,masker,g)
        seed=g["cohort_seed"]
        method=g.get("method") or g["case"]
        if cohort=="P101" and method in ("B0","NIAM"):
            pair[g["request_id"]][method]=(g["token_ids"],ph,status)
        reason=("NO_EOS" if m["first_eos"] is None else
            "C2_PREFIX_RULE" if (m["first_mask_invalid"] is not None or not m["complete_eos"]) else
            "NATIVE_GRAPH_REJECT" if native is False else "NATIVE_GRAPH_UNKNOWN" if native is None else
            "PARAMETERIZED_FAMILY" if status=="PARAMETERIZED_FAMILY" else
            "UNIQUE_CIF" if status=="UNIQUE_CIF" else "OTHER_FROZEN_BACKEND")
        out.append(dict(cohort=cohort,training_seed=seed,method=method,sample_id=g["sample_id"],request_id=g["request_id"],
                        native=bool(native) if native is not None else None,outcome=status,failure_stage=reason,source=path,**m))
    assert Counter(r["cohort"] for r in out)=={"P93":6000,"P101":7500}
    assert len({r["sample_id"] for r in out})==13500
    csvout(R/"P103_rollout_per_request.csv",out)
    stats=[]
    for c in ("P93","P101"):
        whole=[q for q in out if q["cohort"]==c]
        for s,m in [("ALL","ALL"),*sorted({(r["training_seed"],r["method"]) for r in whole})]:
            data=[q for q in whole if s=="ALL" or (q["training_seed"],q["method"])==(s,m)]
            group=Counter(q["failure_stage"] for q in data)
            stats.append(dict(cohort=c,seed=s,arm=m,n=len(data),primary=group,backend_states=Counter(q["outcome"] for q in data),
                tokens=sum(q["observed_prefix_len"] for q in data),no_eos=sum(q["first_eos"] is None for q in data),
                first_mask_invalid=sum(q["first_mask_invalid"] is not None for q in data),
                first_dead=sum(q["first_dead_prefix"] is not None for q in data),
                first_unaddressable=sum(q["first_unaddressable_node"] is not None for q in data),
                raw_argmax_changed=sum(q["masked_raw_argmax"] for q in data),
                no_gold_cause="NOT_AVAILABLE"))
    csvout(R/"P103_rollout_error_summary.csv",stats)
    comparisons=[]
    for q,v in pair.items():
        a,ap,ar=v["B0"]
        b,bp,br=v["NIAM"]
        div=next((i for i,(u,v) in enumerate(zip(a,b,strict=True)) if u!=v),None)
        comparisons.append(dict(request=q,first_token_disagreement=div,common_prefix_phase=ap[div] if div is not None and div<len(ap) and div<len(bp) else None,
              B0_status=ar,NIAM_status=br,causal_error=False))
    assert len(comparisons)==1500
    csvout(R/"P103_paired_sampling_divergence.csv",comparisons)
    phases=Counter(x["common_prefix_phase"] for x in comparisons if x["common_prefix_phase"])
    pos=[r["first_token_disagreement"] for r in comparisons if r["first_token_disagreement"] is not None]
    p37=read(auth(37,"data/online_tape_audit.json"))
    write(D/"rollout.json",dict(aggregate=[c for c in stats if c["seed"]=="ALL"],paired_NIAM_B0=dict(n=len(comparisons),
        n_divergent=len(pos),quantiles=np.quantile(pos,[.1,.5,.9]).tolist(),phase=phases),
        independent_P37_frozen_online=p37,wall_s=time.monotonic()-begin))
    print("P103 rollout replay PASS",len(out),len(comparisons),flush=True)

if __name__=="__main__":
    main()
