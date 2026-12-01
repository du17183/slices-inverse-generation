"""Recheck 44 native rejections and the 34 archived EOS suffix witnesses."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import io
import sys
import time

import numpy as np
from common74 import *
from audit73 import graph_check, GRAPH_RETURNS
from common73 import vocabularies
from constraints import Grammar
from mask30 import Prefix, Masks
from graph53 import bag, reverse, canonical_chart, Graph
from matrix74 import graph_matrices, subgroups, tuple_text, data
from feasibility73 import continuation_cost, action_cost
sys.path.insert(0,str(H/"eos_replay/P74C_eos_reserve_patch"))
from eos_reserve import allowed_with_eos_reserve


def accept(g,text,seed):
    out=io.StringIO()
    with redirect_stdout(out),redirect_stderr(out):
        passed,line,excepts=graph_check(text,seed,g)
    return dict(passed=passed,line=line,branch="PASS" if passed else GRAPH_RETURNS.get(line,"UNKNOWN"),
                caught=excepts,stdout=out.getvalue())


def head(text,g):
    words=text.split()
    return words[:next(i for i,w in enumerate(words) if w in g.elements)]


def minimal_fixture(g,original,parsed,expected,seed):
    prefix=head(original,g)
    n=len(parsed.elements)
    elements=parsed.elements
    alive=list(parsed.edges)
    count=0
    def admissible(z):
        nonlocal count
        if len({u for e in z for u in e[:2]})!=n:
            return False
        count+=1
        ans=accept(g,tuple_text(elements,z,prefix),seed)
        return not ans["passed"] and ans["line"]==expected
    # Proof for one-edge minimality under all nodes retained and same source return.
    changed=True
    while changed:
        changed=False
        for j in range(len(alive)):
            branch=alive[:j]+alive[j+1:]
            if admissible(branch):
                alive=branch
                changed=True
                break
    assert not any(admissible(alive[:j]+alive[j+1:]) for j in range(len(alive)))
    return dict(elements=list(elements),raw_edges=alive,retained=len(alive),raw_original=len(parsed.edges),
                one_edge_minimal_with_same_branch=True,replays=count,
                derived_slices=tuple_text(elements,alive,prefix))


def validate44(g,gen,funnel):
    rows=[]
    for sid,row in funnel.items():
        if row["original_status"]!="NATIVE_GRAPH_REJECTED":continue
        d=gen[sid]
        origin=d["slices"]
        rng=d["rng_seed"]+d["candidate_id"]
        check=accept(g,origin,rng)
        assert not check["passed"] and check["line"]==row["native_return_line"]
        raw,es,el,sg=data(g.parser,origin)
        k=len(el)
        gp=graph_matrices(k,es)
        lifts= subgroups(gp[2],gp[4],es)
        assert row["token_replay_complete"] and row["S2"]=="PASS"
        assert d["first_eos"] is not None
        views={}
        prefix=head(origin,g)
        reindex=list(reversed(range(k)))
        orbit=[("node_reversal",[el[i] for i in reindex],
                [(reindex[u],reindex[v],x,y,z) for u,v,x,y,z in raw.edges]),
               ("edge_order",el,list(reversed(raw.edges))),
               ("edge_orientation",el,[reverse(e) for e in raw.edges]),
               ("cell_axis_permutation",el,[(u,v,y,z,x) for u,v,x,y,z in raw.edges]),
               ("combined", [el[i] for i in reindex],
                [(reindex[v],reindex[u],-y,-z,-x) for u,v,x,y,z in reversed(raw.edges)])]
        for name,ele,ed in orbit:
            view=tuple_text(ele,ed,prefix)
            # Undo the known physical equivalence map before canonical bag comparison.
            decoded,_,_,_=data(g.parser,view)
            back=list(decoded.edges)
            if name in {"node_reversal","combined"}:
                back=[(reindex[u],reindex[v],x,y,z) for u,v,x,y,z in back]
            if name in {"cell_axis_permutation","combined"}:
                back=[(u,v,z,x,y) for u,v,x,y,z in back]
            assert bag(back)==bag(raw.edges)
            views[name]=accept(g,view,rng)
            views[name]["text"]=view
        reduced=minimal_fixture(g,origin,raw,check["line"],rng)
        rows.append(dict(sample_id=sid,first_eos=d["first_eos"],original_tokens=d["token_ids"],source=ident(Path(d["source"])),
                         origin=origin,elements=el,space_group=sg,raw_edges=raw.edges,backend_edges=es.tolist(),
                         loops=sum(u==v for u,v,*_ in raw.edges),cycles=len(gp[4]),quotient_components=len(gp[2]),
                         zero_axis=np.flatnonzero(np.count_nonzero(es[:,2:],axis=0)==0).tolist(),
                         groups=lifts[0],lift=lifts[1],
                         same_chart_normalized_edges=[(list(e),n) for e,n in sorted(bag(raw.edges).items())],
                         gauge_chart=[[int(c) for c in row] for row in canonical_chart(raw)],reachable_in_original_C2=True,parser_roundtrip=True,
                         original_reject=check,views=views,reduced=reduced))
    assert len(rows)==44
    write("graph_validation/44_graphs.json",rows)
    csvout("graph_validation/44_rejection_summary.csv",[
        dict(sample_id=r["sample_id"],branch=r["original_reject"]["branch"],line=r["original_reject"]["line"],
             axes_missing=r["zero_axis"],cycles=r["cycles"],raw_edges=r["reduced"]["raw_original"],
             reduced_edges=r["reduced"]["retained"],minimal=r["reduced"]["one_edge_minimal_with_same_branch"],
             transformed_decision_disagreements=sum(v["passed"] for v in r["views"].values()),
             transformed_branch_disagreements=sum(v["line"]!=r["original_reject"]["line"] for v in r["views"].values()))
        for r in rows])
    return rows


def validate_eos(g,gen,funnel):
    original=Masks(g)
    receipts=read(P73/"feasibility_verifier/per_failed_request.json")
    wit={r["sample_id"]:r for r in receipts if r["diagnostic"]=="D1_C2_LENGTH_TO_EOS"}
    results=[]
    by_condition=Counter()
    tests=0
    untouched=0
    for sid,gen_record in gen.items():
        raw=gen_record["token_ids"]
        state=Prefix(g)
        bounds=[]
        first_removed=None
        full_path=[]
        last=None
        for t,token in enumerate(raw):
            r=415-t
            old=original.allowed_ids(state,r)
            reserved=allowed_with_eos_reserve(state,r,original)
            assert token in old
            exact=tuple(i for i in old if action_cost(state,g.itos[i])<=r-1)
            assert reserved==exact
            assert (g.stoi["<"] in old)==(g.stoi["<"] in reserved)
            tests+=1
            pre=state.phase
            if token not in reserved and first_removed is None:
                first_removed=t
            snapshot=dict(t=t,remaining=r,phase=pre,covered=len(state.covered),nodes=state.n,
                          selected_id=token,selected=g.itos[token],selected_survives=token in reserved,
                          base_eos_allowed=g.stoi["<"] in old,source_allowed=sorted(old),reserved_allowed=sorted(reserved),
                          min_to_eos=continuation_cost(state),min_content=continuation_cost(state)-1)
            if sid in wit:
                full_path.append(snapshot)
            if r<=9: bounds.append(snapshot)
            state.append(g.itos[token])
            if pre=="image":
                last=[t,state.u,state.v,g.itos[token]]
            if token==g.stoi["<"]:
                assert first_removed is None
                untouched+=1
                break
        if sid not in wit:
            assert gen_record["first_eos"] is not None
            continue
        z=wit[sid]
        assert first_removed==z["t"] and gen_record["first_eos"] is None
        k=first_removed
        branch=Prefix(g)
        for t,token in enumerate(raw[:k]):
            assert token in allowed_with_eos_reserve(branch,415-t,original)
            branch.append(g.itos[token])
        recovered=[]
        for j,w in enumerate(z["c2_witness"],k):
            token=g.stoi[w]
            assert token in allowed_with_eos_reserve(branch,415-j,original)
            branch.append(w)
            recovered.append(token)
        assert branch.phase=="ended" and z["c2_witness"][-1]=="<"
        text=" ".join(branch.words)
        checked=accept(g,text,gen_record["rng_seed"]+gen_record["candidate_id"])
        assert checked["passed"]
        rg,edge,ele,sg=data(g.parser,text)
        reproduced=tuple_text(ele,rg.edges,head(text,g))
        assert reproduced==text
        before=full_path[k]
        final=full_path[-1]
        ready=sum(x["base_eos_allowed"] for x in full_path)
        by_condition.update({"EOS_once_available":ready>0,"EOS_available_at_last_slot":final["base_eos_allowed"],
                             "EOS_available_at_first_removed":before["base_eos_allowed"],
                             "Full_coverage_after_expiry":len(state.covered)==state.n and state.phase=="edge"})
        results.append(dict(sample_id=sid,original_source=ident(Path(gen_record["source"])),first_removed=k,
                       source_mask_all_actions=True,original_eos=gen_record["first_eos"],token_ids=raw,
                       token_tail=raw[-9:],last_complete=last,last_states=bounds,first_removed_state=before,
                       eos_available_state_count=ready,original_finished_graph_at_exhaustion=state.phase=="edge" and len(state.covered)==state.n,
                       patched_suffix=z["c2_witness"],eos_position_under_replay=k+len(recovered)-1,
                       native=checked,parser_roundtrip=True,historical_CIF_for_witness=NA,reasonable=NA))
    assert len(results)==34 and untouched==1466
    write("eos_replay/34_trajectories.json",results)
    csvout("eos_replay/34_result_summary.csv",[
        dict(sample_id=r["sample_id"],prune_at=r["first_removed"],patch_eos_at=r["eos_position_under_replay"],
             had_eos_before_expiry=r["eos_available_state_count"]>0,
             final_original_state=r["last_states"][-1]["phase"],
             final_original_eos_allowed=r["last_states"][-1]["base_eos_allowed"],
             parser=r["parser_roundtrip"],native=r["native"]["passed"],CIF=r["historical_CIF_for_witness"]) for r in results])
    write("eos_replay/receipt.json",dict(no_eos_cases=len(results),archived_valid_paths_retained=untouched,
             checked_positions=tests,conditions=by_condition,exact_patch_positions=tests))
    return results


def main():
    host()
    start=time.monotonic()
    g=Grammar(vocabularies()[0])
    gen={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_generation.jsonl.gz") if r["arm"]=="C2"}
    funnel={r["sample_id"]:r for r in read(P73/"failure_funnel/request_records.json") if r["arm"]=="C2"}
    eos=validate_eos(g,gen,funnel)
    print("EOS",len(eos),"elapsed",time.monotonic()-start,flush=True)
    rejects=validate44(g,gen,funnel)
    q=dict(reasons=Counter(x["original_reject"]["branch"] for x in rejects),
           n_variants=sum(len(x["views"]) for x in rejects),
           variant_accept=sum(v["passed"] for x in rejects for v in x["views"].values()),
           variant_branch_difference=sum(v["line"]!=x["original_reject"]["line"] for x in rejects for v in x["views"].values()),
           cases=len(rejects),minimal=sum(x["reduced"]["one_edge_minimal_with_same_branch"] for x in rejects),
           elapsed=time.monotonic()-start)
    write("graph_validation/receipt.json",q)
    print(q,flush=True)

if __name__=="__main__":main()
