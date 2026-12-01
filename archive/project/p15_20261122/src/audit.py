"""Readout, graph membership, and corpus diagnostics on fixed P14 IDs."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np
from pymatgen.core import Element
from slices.core import SLICES

P15=Path(__file__).resolve().parents[1]
P14=P15.parent
ELEMENTS={str(x) for x in Element}
IMAGE=re.compile(r"[+o-]{3}\Z")


def read_jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def dump(name, data):
    with (P15/name).open("x") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def rows_csv(name, rows):
    with (P15/name).open("x",newline="") as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def integer(token):
    return token.isascii() and token.isdecimal()


def key(u,v,w):
    if u>v:
        return v,u,w.translate(str.maketrans("+-","-+"))
    return u,v,w


def parse(words):
    a=next(j for j,w in enumerate(words) if w in ELEMENTS)
    b=next(j for j in range(a,len(words)) if integer(words[j]))
    elements=words[a:b]
    assert all(w in ELEMENTS for w in elements)
    assert (len(words)-b)%3==0
    edges=[(int(u),int(v),t) for u,v,t in zip(words[b::3],words[b+1::3],words[b+2::3])]
    assert all(0<=u<len(elements) and 0<=v<len(elements) and IMAGE.fullmatch(t) for u,v,t in edges)
    covered={q for e in edges for q in e[:2]}
    return a,b,elements,edges,covered


def quant(xs):
    if not xs:
        return None
    return dict(zip(("min","p25","median","p75","max"),map(float,np.quantile(xs,[0,.25,.5,.75,1]))))


def describe(rs):
    return dict(n=len(rs),first_eos_missing=sum(r["eos"] is None for r in rs),
                eos=quant([r["eos"] for r in rs if r["eos"] is not None]),
                length=quant([r["length"] for r in rs]),
                n_atoms=quant([r["n_nodes"] for r in rs]),
                n_edges=quant([r["n_edges"] for r in rs]),
                edges_per_node=quant([r["n_edges"]/r["n_nodes"] for r in rs]),
                repeated_edge= sum(r["duplicate_edges"]>0 for r in rs),
                proper_tail=sum(r["pad_only_tail"] for r in rs),
                coverage=quant([r["coverage"] for r in rs]),
                nodes_highest_missing=sum(r["node_ids"][-1] in r["uncovered"] for r in rs))


def main():
    audit_rows=list(csv.DictReader((P14/"reports/graph_reject_audit.csv").open()))
    native={ (r["run"],int(r["request"])):int(r["line"]) for r in audit_rows }
    d=SLICES(relax_model="none")
    all_rows=[]; graphs=[]; training=[]
    element_group={k:Counter() for k in ("uncovered","covered_in_failure","reasonable","training")}
    index_group={k:Counter() for k in element_group}
    token_group={k:Counter() for k in ("failed","reasonable","training")}
    for run in sorted((P14/"experiments").glob("baseline_*")):
        ev=run/"evaluation"
        raw=read_jsonl(run/"samples.jsonl")
        er=json.loads((ev/"outcomes.json").read_text())
        assert len(raw)==len(er)==100
        assert er==read_jsonl(ev/"raw_reconstruction.jsonl") or all(
            all(b.get(k)==v for k,v in a.items()) for a,b in zip(read_jsonl(ev/"raw_reconstruction.jsonl"),er))
        pr={k:read_jsonl(ev/f"proxy_{k}.jsonl") for k in ("formation_energy_per_atom","band_gap")}
        v=json.loads((run/"vocab.json").read_text())
        words={int(i):t for i,t in v["itos"].items()}
        assert len(words)==len(v["stoi"])==183 and all(v["stoi"][w]==i for i,w in words.items())
        task,seed=run.name.removeprefix("baseline_").split("_seed")
        for i,(r,e) in enumerate(zip(raw,er)):
            assert r["candidate_id"]==e["candidate_id"]==i and r["token_ids"]==e["token_ids"]
            assert len(r["token_ids"])==415
            ts=[words[t] for t in r["token_ids"]]
            text=" ".join(t for t in ts if t!="<")
            eos=ts.index("<") if "<" in ts else None
            tail=eos is not None and all(t=="<" for t in ts[eos+1:])
            assert text==r["slices"]==e["slices"] and eos==r["first_eos"]
            assert " ".join(ts[:eos])==r["slices_first_eos"]
            assert len(text.split())==r["content_tokens"]
            pad_kept=sum(w=="<" for w in text.split())
            assert pad_kept==0
            outcome="REASONABLE" if e["reasonable"] else ("GEOMETRY_REJECTED" if e["full_reconstruction"] else e["status"])
            prop={k:x[i] for k,x in pr.items()}
            for k,x in prop.items():
                assert x["id"]==i and x["target"]==r["condition"].get(k)
            line=native.get((run.name,i))
            sample_id=f"{task}:{seed}:{i:03d}"
            a=dict(sample_id=sample_id,task=task,seed=int(seed),request=i,run=run.name,targets=r["condition"],
                   system=r["target_system"],rng_seed=r["rng_seed"],token_ids=r["token_ids"],first_raw_token=ts[0],corrected_slices=text,
                   first_eos_text=r["slices_first_eos"],readout_matches_native=True,first_nonpad_retained=True,
                   eos=eos,raw_length=len(ts),length=len(text.split()),no_eos_at_horizon=eos is None,max_content_length=len(text.split())==415,
                   pad_only_tail=tail,pad_removed=ts.count("<"),bos_inside=">" in ts,vocab_consistent=True,
                   syntax=e["syntax_valid"],parser=e["parse_ok"],native_graph=e["native_graph_ok"],first_graph_reject_line=line,
                   reconstruction=e["full_reconstruction"],reasonable=e["reasonable"],relax_converged=e["relax_converged"],evaluation=prop,
                   final_state=outcome,error=e.get("error"))
            all_rows.append(a)
            if not e["parse_ok"]:
                continue
            start,edge_start,elements,edges,covered=parse(text.split())
            d.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
            native_edges={key(int(u),int(v),"".join("-o+"[int(x)+1] for x in w)) for (u,v),w in zip(d.edge_indices,d.to_jimages)}
            unique={key(*e) for e in edges}
            assert unique==native_edges and elements==list(d.atom_symbols)
            assert covered=={i for u,v,_ in native_edges for i in (u,v)}
            ids=set(range(len(elements)))
            missing=sorted(ids-covered)
            if line==511:
                assert missing
            g={k:a[k] for k in ("sample_id","run","task","seed","eos","length","pad_only_tail","first_graph_reject_line","final_state")}
            g.update(n_nodes=len(elements),n_edges=len(edges),n_unique_edges=len(unique),duplicate_edges=len(edges)-len(unique),
                     n_self_edges=sum(u==v for u,v,_ in edges),node_ids=sorted(ids),covered=sorted(covered),uncovered=missing,
                     missing_elements=[elements[i] for i in missing],node_elements=elements,
                     node_positions=[start+i for i in sorted(ids)],missing_positions=[start+i for i in missing],
                     edge_start=edge_start,last_content_token=text.split()[-1],
                     edges=edges,endpoint_occurrences=dict(Counter(q for e in edges for q in e[:2])),
                     nonconsecutive_used_ids=sorted(covered)!=list(range(len(covered))),valid_periodic_labels=True,
                     coverage=len(covered)/len(ids),no_eos_at_horizon=eos is None,
                     edge_parser_agreement=True,first_eos_matches_official=(a["first_eos_text"]==text),
                     cover_at_first_eos=False,time_after_last_edge=None)
            if eos is not None:
                try:
                    _,_,nn,ee,cc=parse(a["first_eos_text"].split())
                    g["cover_at_first_eos"]=len(nn)==len(cc)
                    g["time_after_last_edge"]=eos-len(a["first_eos_text"].split())
                except (ValueError,StopIteration,AssertionError):
                    pass
            graphs.append(g)
            if line==511:
                token_group["failed"].update(text.split())
                for j,name in enumerate(elements):
                    dest="uncovered" if j in missing else "covered_in_failure"
                    element_group[dest][name]+=1
                    index_group[dest][str(j)]+=1
            elif outcome=="REASONABLE":
                token_group["reasonable"].update(text.split())
                element_group["reasonable"].update(elements)
                index_group["reasonable"].update(str(i) for i in ids)
    assert len(all_rows)==len({a["sample_id"] for a in all_rows})==900
    assert len(graphs)==732
    for r in csv.DictReader((P14/"data/splits/train.csv").open()):
        text=r["SLICES"].strip()
        w=text.split()
        _,_,ele,edges,covered=parse(w)
        token_group["training"].update(w)
        element_group["training"].update(ele)
        index_group["training"].update(str(i) for i in range(len(ele)))
        training.append(dict(n_nodes=len(ele),n_edges=len(edges),coverage=len(covered)/len(ele),eos=len(w),length=len(w),
                             node_ids=list(range(len(ele))),covered=list(covered),uncovered=sorted(set(range(len(ele)))-covered),
                             duplicate_edges=len(edges)-len({key(*e) for e in edges}),pad_only_tail=True))
    f=[r for r in graphs if r["first_graph_reject_line"]==511]
    g=[r for r in graphs if r["final_state"]=="REASONABLE"]
    assert len(f)==396 and len(g)==318
    with (P15/"data/P15_sample_ledger.jsonl").open("x") as ff:
        for r in all_rows:
            ff.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    rows_csv("data/P15_sample_ledger.csv",all_rows)
    rows_csv("data/P15_uncovered_nodes.csv",f)
    rows_csv("data/P15_all_parsed_graphs.csv",graphs)
    rows_csv("data/P15_token_frequencies.csv",[dict(token=k,**{n:c[k] for n,c in token_group.items()}) for k in sorted(set().union(*token_group.values()))])
    rows_csv("data/P15_element_frequencies.csv",[dict(element=k,**{n:c[k] for n,c in element_group.items()}) for k in sorted(set().union(*element_group.values()))])
    rows_csv("data/P15_node_index_frequencies.csv",[dict(index=int(k),**{n:c[k] for n,c in index_group.items()}) for k in sorted(set().union(*index_group.values()),key=int)])
    counts=dict(Counter(r["final_state"] for r in all_rows))
    other=dict(Counter(r["final_state"] for r in all_rows if r["final_state"] not in ("REASONABLE","NATIVE_GRAPH_REJECTED")))
    result=dict(final_states=counts,other_states=other,missing_count=Counter(map(lambda r:len(r["uncovered"]),f)),
           last_node_missing=sum(r["node_ids"][-1] in r["uncovered"] for r in f),
           missing_position_fraction=quant([i/(r["n_nodes"]-1) for r in f for i in r["uncovered"] if r["n_nodes"]>1]),
           missing_positions_in_sequence=quant([i/r["length"] for r in f for i in r["missing_positions"]]),
           shortest_possible_more_tokens_at_eos=quant([3*((len(r["uncovered"])+1)//2) for r in f if r["eos"] is not None]),
           failure_eos_no_pad_payload=sum(r["eos"] is not None and not r["pad_only_tail"] for r in f),
           failure_last_content_image=sum(bool(IMAGE.fullmatch(r["last_content_token"])) for r in f),
           no_eos_all=sum(r["eos"] is None for r in all_rows),
           raw_bos_all=sum(r["bos_inside"] for r in all_rows),
           p14_official_vs_first_eos_diff=sum(r["first_eos_text"]!=r["corrected_slices"] for r in all_rows),
           failure_edges_agree=sum(r["edge_parser_agreement"] for r in f),
           training=describe(training),training_uncovered=sum(bool(r["uncovered"]) for r in training),
           failures=describe(f),reasonable=describe(g),
           by_run={k:dict(failure=describe([r for r in f if r["run"]==k]),
                          reasonable=describe([r for r in g if r["run"]==k])) for k in sorted({r["run"] for r in graphs})},
           element_counts={n:dict(c) for n,c in element_group.items()},index_counts={n:dict(c) for n,c in index_group.items()})
    dump("data/audit_summary.json",result)
    print({k:v for k,v in result.items() if k not in ("by_run","element_counts","index_counts")})


if __name__=="__main__":
    main()
