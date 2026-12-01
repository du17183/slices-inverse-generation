"""Use the official generator, retaining checked graph equivalence and every requested slot."""
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr,redirect_stdout
from io import StringIO
import json
import os
import random
import re
import traceback

import numpy as np
from pymatgen.core import Element,Structure
from slices.core import SLICES

from common import DESIGN,HERE,ROOT,VOCAB,cohort,load,records,seed,write

ELEMENTS={str(e) for e in Element}
ENCODER=None
STOI=None


def install():
    global ENCODER,STOI
    ENCODER=SLICES(graph_method="econnn",relax_model="none")
    STOI=load(VOCAB)["stoi"]


def graph(symbols,indices,images,number):
    return (list(symbols),[(int(u),int(v),*(int(x) for x in t))
                          for (u,v),t in zip(indices,images,strict=True)],number)


def permute_edges(edges,mapping,unordered=True):
    result=[]
    for u,v,a,b,c in edges:
        edge=(mapping[u],mapping[v],a,b,c)
        reversed_edge=(mapping[v],mapping[u],-a,-b,-c)
        result.append(min(edge,reversed_edge) if unordered else edge)
    return result


def witness(reference,current):
    left,edges,n=reference
    right,target,m=current
    if n!=m or Counter(left)!=Counter(right):
        return False,None,None
    positions=defaultdict(deque)
    for i,x in enumerate(right):
        positions[x].append(i)
    mapping=[positions[x].popleft() for x in left]
    remapped=permute_edges(edges,mapping)
    recovered=permute_edges(target,range(len(right)))
    same=Counter(remapped)==Counter(recovered)
    return same,sum(u!=v for u,v in enumerate(mapping)),remapped!=recovered


def edit_distance(left,right):
    """Exact unit-cost token Levenshtein distance, using bit-vector DP."""
    if not left:
        return len(right)
    pattern=defaultdict(int)
    for pos,token in enumerate(left):
        pattern[token]|=1<<pos
    positive=(1<<len(left))-1
    negative=0
    last=1<<(len(left)-1)
    cost=len(left)
    for token in right:
        matches=pattern[token]
        active=matches|negative
        horizontal=(((matches&positive)+positive)^positive)|matches
        gain=negative|~(horizontal|positive)
        loss=positive&horizontal
        cost+=int(bool(gain&last))-int(bool(loss&last))
        gain=(gain<<1)|1
        loss<<=1
        positive=loss|~(active|gain)
        negative=gain&active
    return cost


def check(group,view,reference):
    words=view.split(" ")
    result=dict(tokens=len(words),fixed_vocab=True,window415=len(words)+1<=415,
                missing_words=sorted(set(words)-STOI.keys()),parsed=False,graph_ok=False,
                witness=False,canonical=None)
    result["fixed_vocab"]=not result["missing_words"]
    first_numeric=next((i for i,w in enumerate(words) if w.isascii() and w.isdecimal()),None)
    if first_numeric is None or (len(words)-first_numeric)%3:
        return dict(result,error="INCOMPLETE_EDGE")
    if not all(a.isdecimal() and b.isdecimal() and re.fullmatch("[+o-]{3}",c)
               for a,b,c in zip(words[first_numeric::3],words[first_numeric+1::3],words[first_numeric+2::3])):
        return dict(result,error="EDGE_SYNTAX_ERROR")
    try:
        ENCODER.from_SLICES(view,strategy=4,fix_duplicate_edge=False)
        result["parsed"]=True
        result["nodes"]=len(ENCODER.atom_symbols)
        parsed=graph(ENCODER.atom_symbols,ENCODER.edge_indices,ENCODER.to_jimages,ENCODER.space_group_num)
        same,changed,moved=witness(reference,parsed)
        result.update(witness=same,reindexed_atoms=changed,edge_order_changed=moved)
        if result["nodes"]>20:
            return dict(result,error="NODE_LIMIT")
        np.random.seed(seed("parsed_graph",group))
        result["graph_ok"]=bool(ENCODER.check_SLICES(view,strategy=4,dupli_check=False))
        if result["graph_ok"]:
            result["canonical"]=ENCODER.get_canonical_SLICES(view,strategy=4).strip()
    except Exception as exception:
        return dict(result,error=repr(exception),traceback=traceback.format_exc())
    return result


def propose(item):
    group,row=item
    started_notes=StringIO()
    proposed=[]
    trace=[]
    reference=None
    transform=ENCODER.structure2crystal_graph_rep
    get_slices=ENCODER.get_slices_by_strategy

    def reference_graph(structure):
        nonlocal reference
        a,e,t,n=transform(structure)
        reference=graph([str(Element.from_Z(int(z))) for z in a],e,t,n)
        return a,e,t,n

    def count_serialize(*args):
        string=get_slices(*args)
        trace.append(string.strip())
        return string

    result=dict(group=group,split=row["split"],views=[],encode_error=None)
    with redirect_stdout(started_notes),redirect_stderr(started_notes):
        s=Structure.from_str(row["cif"],fmt="cif")
        result["reduced_formula"]=s.composition.reduced_formula
        result["elements"]=sorted(x.symbol for x in s.composition.elements)
        try:
            random.seed(seed("random_views",group))
            np.random.seed(seed("formula_graph",group))
            ENCODER.structure2crystal_graph_rep=reference_graph
            ENCODER.get_slices_by_strategy=count_serialize
            proposed=[x.strip() for x in ENCODER.structure2randomSLICES(
                s,strategy=4,num=DESIGN["official_random_view_target"],
                batch_multiplier=DESIGN["official_batch_multiplier"])]
        except Exception:
            result["encode_error"]=traceback.format_exc()
        finally:
            del ENCODER.structure2crystal_graph_rep
            del ENCODER.get_slices_by_strategy
        result["serializer_outputs"]=len(trace)
        result["serializer_duplicates"]=len(trace)-len(set(trace))
        result["source_nonunit_images"]=sum(any(abs(i)>1 for i in e[2:]) for e in reference[1]) if reference else None
        result["encoder_reference"]=trace[0] if trace else None
        if reference is None:
            # An encoder failure is preserved. A source reconstruction remains independently eligible.
            reference=([],[],None)
        source=row["SLICES"].strip()
        unique=list(dict.fromkeys([source,*proposed]))
        for i,view in enumerate(unique):
            official=view in proposed
            record=check(group,view,reference)
            baseline=(trace[0] if trace else source).split(" ")
            current=view.split(" ")
            record.update(group=group,split=row["split"],view_id=i,
                          source=view==source,official=official,slices=view,
                          edit_tokens_to_encoder=edit_distance(baseline,current),
                          length_change=len(current)-len(baseline))
            result["views"].append(record)
    result["notes"]=started_notes.getvalue()
    return result


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    data=records()
    order=cohort(data)
    plan=sorted(data,key=order.get)
    write("data/cohort_plan.json",dict(pilot=[g for g in plan if order[g][0]==0],all=plan))
    with ProcessPoolExecutor(max_workers=DESIGN["cpu_workers"],initializer=install) as executor:
        with (HERE/"data/encoding.jsonl").open("x",buffering=1) as output:
            for i,row in enumerate(executor.map(propose,((g,data[g]) for g in plan),chunksize=3),start=1):
                output.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                if i%200==0:
                    print(f"encode {i}/{len(plan)}",flush=True)
    print(f"PASS: {len(plan)} distinct source groups visited",flush=True)


if __name__=="__main__":
    main()
