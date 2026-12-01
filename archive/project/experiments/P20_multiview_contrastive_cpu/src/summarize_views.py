"""Produce per-group valid views and a conservative mutually matching set."""
import argparse
from collections import Counter,defaultdict
import gzip
from itertools import combinations
import json

import numpy as np

from common import HERE,DESIGN,cohort,load,read_lines,seed,write
from views import edit_distance


def maximum_clique(ids,pairs):
    for count in range(len(ids),0,-1):
        for subset in combinations(sorted(ids),count):
            if all(pairs.get((i,j),False) for i,j in combinations(subset,2)):
                return list(subset)
    return []


def describe(items):
    if not items:
        return None
    x=np.asarray(items)
    q=np.quantile(x,[0,.05,.5,.95,1])
    return dict(n=len(x),mean=float(x.mean()),min=float(q[0]),p05=float(q[1]),median=float(q[2]),
                p95=float(q[3]),max=float(q[4]))


def load_outputs(scopes):
    corpus={}
    for scope in scopes:
        with gzip.open(HERE/f"data/reconstruction_{scope}.jsonl.gz","rt") as rows:
            for line in rows:
                task=json.loads(line)
                assert task["group"] not in corpus
                corpus[task["group"]]=task
    return corpus


def analyze(selected,audit):
    counts=Counter()
    errors=Counter()
    sizes=Counter()
    cliques=Counter()
    rcounts=Counter()
    pair_edits=[]
    edits=[]
    times=[]
    canonical_diversity=Counter()
    pairs_by_group=[]
    negative_strings=defaultdict(set)
    official_hash_strings={}
    for row in selected:
        group=row["group"]
        reconstruction=audit[group]
        outcomes={r["view_id"]:r for r in reconstruction["views"]}
        official=[v for v in row["views"] if v["official"]]
        qualified=[]
        sizes[len(official)]+=1
        assert set(outcomes)=={r["view_id"] for r in row["views"]}
        counts["serializer_outputs"]+=row["serializer_outputs"]
        counts["serializer_duplicates"]+=row["serializer_duplicates"]
        counts["canonical_views"]+=len({v["canonical"] for v in official if v.get("canonical") is not None})
        canonical_diversity[len({v["canonical"] for v in official if v.get("canonical") is not None})]+=1
        counts["input_graph_nonunit_images"]+=row["source_nonunit_images"] or 0
        for a,b in combinations(official,2):
            pair_edits.append(edit_distance(a["slices"].split(" "),b["slices"].split(" ")))
        for v in official:
            edits.append(v["edit_tokens_to_encoder"])
            negative_strings[v["slices"]].add(group)
            idv=v["view_id"]
            out=outcomes[idv]
            status=out["status"]
            valid=out["match_source"] and v["witness"]
            counts["all_official"]+=1
            counts["native_valid"]+=v["graph_ok"]
            counts["usable_tokens_and_graph"]+=v["graph_ok"] and v["fixed_vocab"] and v["window415"] and v["witness"]
            counts["explicit_witness"]+=v["witness"]
            counts["source_same_text"]+=v["source"]
            counts["edge_order_changed"]+=bool(v.get("edge_order_changed"))
            counts["node_order_changed"]+=bool(v.get("reindexed_atoms"))
            counts["sum_reindexed_atoms"]+=v.get("reindexed_atoms") or 0
            counts["nonzero_length_change"]+=v["length_change"]!=0
            counts["complete_final"]+=out.get("stages")==3
            counts["positive_source"]+=valid
            counts["last_stage_match_if_incomplete"]+=out["status"]=="NO_REFINED_ENDPOINT" and out.get("structure_match_at_last_stage",False)
            counts["source_mismatch_of_complete"]+=out.get("stages")==3 and not valid
            counts["decode_attempts"]+=out["wall_s"]>0
            if out["wall_s"]>0:
                times.append(out["wall_s"])
            errors[status]+=1
            if valid:
                qualified.append(idv)
        source_record=next(v for v in reconstruction["views"] if v["source"])
        counts["frozen_source_3d_matches"]+=source_record["match_source"]
        rcounts[len(qualified)]+=1
        pairs={tuple(sorted([a,b])):ok for a,b,ok in reconstruction["pairs"]}
        pair_valid=[pairs[tuple(sorted([a,b]))] for a,b in combinations(qualified,2)]
        counts["official_matched_pairs_tested"]+=len(pair_valid)
        counts["official_matched_pairs_but_different"]+=pair_valid.count(False)
        clique=maximum_clique(qualified,pairs)
        cliques[len(clique)]+=1
        excluded=set(qualified)-set(clique)
        counts["official_positive_excluded_by_pair_check"]+=len(excluded)
        if len(clique)>=2:
            order=sorted(clique,key=lambda x:seed("pair",group,x))
            pairs_by_group.append(dict(group=group,split=row["split"],
                reduced_formula=row["reduced_formula"],elements=row["elements"],
                views=order[:2],mutual_clique=clique))
    duplicates=[dict(slices=x,groups=sorted(gs)) for x,gs in negative_strings.items() if len(gs)>1]
    return dict(n=len(selected),counts=dict(counts),rng_unneeded_after_init=True,
        source_valid_k=dict(rcounts),mutually_valid_k=dict(cliques),proposed_k=dict(sizes),
        failure_status=dict(errors),canonical_distinct_k=dict(canonical_diversity),
        official_views_with_exact_strings_shared_by_group=duplicates,
        body_token_edit_distance_vs_reencoding=describe(edits),
        body_token_edit_distance_official_pairs=describe(pair_edits),
        reconstruction_wall_s_per_view=describe(times),
        avg_valid=sum(k*v for k,v in cliques.items())/len(selected),
        coverage={str(k):sum(v for j,v in cliques.items() if j>=k) for k in (2,3,5)},
        pairs_manifest=pairs_by_group)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    outputs=load_outputs(["pilot"] if args.pilot else ["pilot","remaining"])
    target=128 if args.pilot else 2141
    assert len(outputs)==target
    encoding=[r for r in read_lines("data/encoding.jsonl") if r["group"] in outputs]
    assert len(encoding)==target
    reports={
        s:analyze([r for r in encoding if s=="all" or r["split"]==s],outputs)
        for s in ("all","train","val")
    }
    pairs=reports["all"]["pairs_manifest"]
    splits={s:[x for x in pairs if x["split"]==s] for s in ("train","val")}
    assert not {x["group"] for x in splits["train"]}&{x["group"] for x in splits["val"]}
    pair_ids=[r["group"] for r in pairs]
    assert len(pair_ids)==len(set(pair_ids))
    for data in reports.values():
        del data["pairs_manifest"]
    suffix="_pilot" if args.pilot else ""
    write(f"data/view_statistics{suffix}.json",reports)
    write(f"data/pair_manifest{suffix}.json",splits)
    print("views",[(k,v["n"],v["avg_valid"],v["coverage"]) for k,v in reports.items()],flush=True)


if __name__=="__main__":
    main()
