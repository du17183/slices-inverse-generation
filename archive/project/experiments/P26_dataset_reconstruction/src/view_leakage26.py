"""Audit existing P20 multiview parents, token witnesses and endpoint geometries."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os

from audit_alex import canonical,split_graph
from pymatgen.core import Structure

from io26 import FROZEN,ROOT,load,rows,json_out,csv_out
from structures26 import molecule,composition_key,comparator,pair

P20=ROOT/"experiments/P20_multiview_contrastive_cpu/data"


def check_chunk(work):
    views,protected=work
    result=[]
    matcher=comparator()
    for v in views:
        try:
            s=Structure.from_dict(v["structure"])
        except (ValueError,TypeError,KeyError) as e:
            result.append(dict(group=v["group"],view=v["view_id"],checks=0,matches=[],error=repr(e)))
            continue
        matches=[]
        tests=protected.get(composition_key(s.composition),[])
        for key,st in tests:
            value=pair(matcher,s,st)
            if value!="DISTINCT":
                matches.append(dict(test_group=key,status=value))
        result.append(dict(group=v["group"],view=v["view_id"],checks=len(tests),matches=matches,error=None))
    return result


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    frozen=rows(FROZEN/"metadata/structure_groups.csv")
    group_keys={r["group_id"]:r for r in frozen}
    cf=load(FROZEN/"raw/cifs_filtered.json")
    test=rows(FROZEN/"splits/test.csv")
    exact={r["SLICES"].strip() for r in test}
    body=set()
    for r in test:
        e,g,_=split_graph(r["SLICES"])
        body.add(canonical(e,g))
    protected=defaultdict(list)
    for r in frozen:
        if r["split"]=="test":
            s=molecule(cf[int(r["source_cif_index"])]["cif"])
            protected[composition_key(s.composition)].append((r["group_id"],s))
    counts=Counter()
    per_group={}
    risky=[]
    with (P20/"encoding.jsonl").open() as f:
        for line in f:
            rec=json.loads(line)
            g=rec["group"]
            assert g not in per_group and g in group_keys and group_keys[g]["split"]==rec["split"]
            per_group[g]=rec["split"]
            counts["parent_"+rec["split"]]+=1
            counts["parent_test"]+=rec["split"]=="test"
            for v in rec["views"]:
                counts["views_all"]+=1
                assert v["group"]==g and v["split"]==rec["split"]
                counts["graph_witness"]+=v.get("witness") is True
                text=v.get("slices")
                if not text:
                    continue
                isexact=text.strip() in exact
                counts["text_available"]+=1
                counts["test_exact"]+=isexact
                overlap=None
                try:
                    e,edges,_=split_graph(text)
                    overlap=canonical(e,edges) in body
                except (ValueError,IndexError,KeyError,StopIteration):
                    counts["old_view_lexical_failed"]+=1
                if overlap:
                    counts["test_body_graph"]+=1
                if isexact or overlap:
                    risky.append(dict(group=g,view=v["view_id"],split=rec["split"],exact=isexact,body=overlap))
    all_endpoint=[]
    handled=set()
    for source in ("reconstruction_pilot.jsonl.gz","reconstruction_remaining.jsonl.gz"):
        with gzip.open(P20/source,mode="rt") as f:
            for line in f:
                row=json.loads(line)
                for v in row["views"]:
                    k=(v["group"],v["view_id"])
                    assert k not in handled and v["group"] in per_group
                    handled.add(k)
                    counts["reconstruction_status_"+str(v["status"])]+=1
                    if v.get("structure") is not None:
                        all_endpoint.append(v)
    confirm=[]
    chunks=[(all_endpoint[i:i+64],protected) for i in range(0,len(all_endpoint),64)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for result in pool.map(check_chunk,chunks):
            confirm.extend(result)
    csv_out("data/p20_body_graph_alerts.csv",risky,["group","view","split","exact","body"])
    geom=[]
    for r in confirm:
        for m in r["matches"]:
            geom.append(dict(group=r["group"],view=r["view"],**m))
    csv_out("data/p20_test_endpoint_matches.csv",geom,["group","view","test_group","status"])
    report=dict(parent_count=len(per_group),view_counts=dict(counts),
        encoded_views_with_structure=len(all_endpoint),reconstruction_receipts=len(handled),
        endpoint_pair_checks=sum(r["checks"] for r in confirm),
        endpoint_parse_error=sum(bool(r["error"]) for r in confirm),test_matches=len(geom),
        freeze_test_ids=len(test))
    json_out("data/view_leakage.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
