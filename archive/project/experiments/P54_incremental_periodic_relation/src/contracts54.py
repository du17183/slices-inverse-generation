"""Verify candidate multisets, witnessed transforms, metrics and sealed inputs."""
from collections import Counter, defaultdict
from pathlib import Path
import subprocess

import numpy as np

from common53 import digest,dump,readlines,table
from graph53 import Graph,bag,chart_transform,normalize,canonical_chart
from prefix53 import grammar,prefix_state
from prefix54 import ALIGN,OUT,HOME54,IMAGES,LOOP_IMAGES,candidates
from features54 import features,image_context,IMAGE_INDEX

VAL_FIELDS=("token_exact","token_length_equal","same_completed_count","declared_count_equal","covered_count_equal",
            "mapped_cover_equal","nonzero_count_equal","partial_edge_either","unlabeled_voltage_topology",
            "mapped_topology","p53_relation_exact","fixed_slot_chart_certificate","prefix_same_chart",
            "target_equal_some","target_equal_all_checked","target_disagreement_checked")

def coverage():
    stats=defaultdict(Counter); viewsets=defaultdict(set); group_sets=defaultdict(set)
    counts={"legacy":Counter(),"p54":Counter()}
    for r in readlines(OUT/"alignment_rows.jsonl.gz"):
        k=r["event"]
        p=r["group"],r["view"]
        a=stats[k];a["available"]+=1
        key="legacy" if k in (2,8,16) else "p54"
        cohorts=[key]+(["p54"] if k==8 else [])
        for mode in cohorts:
            for f in VAL_FIELDS:
                if r[f]: viewsets[mode,f].add(p);group_sets[mode,f].add(p[0])
        for f in VAL_FIELDS:
            a[f]+=int(r[f])
        a["prefix_map_multiple"]+=r["map_count_cap9"]>1
        a["prefix_map_cap"]+=r["map_count_cap9"]==9
        a["prefix_none_label_matches_checked"]+=r["prefix_same_chart"] and not r["target_equal_some"]
        a["prefix_all_checked_equal_with_unique_map"]+=r["map_count_cap9"]==1 and r["target_equal_all_checked"]
        progress=r["declared_count_equal"] and r["covered_count_equal"] and r["nonzero_count_equal"]
        for mode in cohorts:
            counts[mode]["available"]+=1
            counts[mode]["progress"]+=progress
            counts[mode]["exact"]+=r["p53_relation_exact"]
        a["matching_progress"]+=progress
        a["matched_without_byte_identity"]+=r["p53_relation_exact"] and not r["token_exact"]
    assert (counts["legacy"]["available"],counts["legacy"]["progress"],counts["legacy"]["exact"])==(22660,2048,237)
    assert len(viewsets["legacy","p53_relation_exact"])==202
    v=defaultdict(Counter)
    for mode in counts:
        for f in VAL_FIELDS:
            v[mode][f]=len(viewsets[mode,f])
    rows=[]
    for k in ALIGN:
        rows.append(dict(event=k,**stats[k]))
    table(OUT/"alignment_summary.csv",rows)
    dump(OUT/"coverage_summary.json",dict(events={str(k):dict(a) for k,a in stats.items()},view_union={a:dict(b) for a,b in v.items()},
        crystal_union={a:{f:len(group_sets[a,f]) for f in VAL_FIELDS} for a in counts},totals={a:dict(b) for a,b in counts.items()},n=7788))
    print("coverage union", {mode:dict(v[mode]) for mode in counts},flush=True)

def transport_case(s,t,rng):
    labels=tuple(s["symbols"])
    src=Graph(labels,tuple(map(tuple,s["committed"])))
    n=len(labels); k=len(src.edges)
    perm=rng.permutation(n)
    directions=rng.integers(0,2,size=k)
    order=rng.permutation(k)
    a=np.array(((0,1,0),(-1,0,0),(0,0,1)),dtype=int)
    shear=np.array(((1,1,0),(0,1,0),(0,0,1)),dtype=int)
    for case,u,shift in (("signed_axes",a,np.zeros((n,3),int)),("basis_and_wrap",shear,rng.integers(-1,2,size=(n,3)))):
        got,inv=chart_transform(src,perm,u,shift,order,directions)
        carry=[None]*k
        from graph53 import reverse
        ids=np.argsort(perm)
        for e,i,flip in zip(got.edges,order,directions):
            z=reverse(e) if flip else e
            carry[i]=(ids[z[0]],ids[z[1]],*z[2:])
        assert canonical_chart(src)==canonical_chart(Graph(src.elements,tuple(carry)))
        newer=dict(s,symbols=got.elements,committed=got.edges,coverage=sorted(perm[s["coverage"]].tolist()))
        options={a:(f,c,image_context(a[0]==a[1],p,q)) for a,f,c,p,q in features(newer)}
        known=set()
        checks=0; out=0; tar_checks=0; tar_out=0
        for (x,y),f,c,p,q in features(s):
            i,j=sorted((perm[x],perm[y]))
            f2,c2,values=options[i,j]
            assert f==f2 and c==c2
            norm=image_context(x==y,p,q)
            for d in LOOP_IMAGES if x==y else IMAGES:
                new=normalize((perm[x],perm[y],*(EMAIL_REDACTED(d)+shift[x]-shift[y])))
                if any(abs(v)>1 for v in new[2:]):
                    out+=1; continue
                assert new not in known
                known.add(new)
                l,r=norm[IMAGE_INDEX[d]],values[IMAGE_INDEX[new[2:]]]
                assert np.array_equal(l if case=="signed_axes" else l[1:], r if case=="signed_axes" else r[1:])
                checks+=1
        # Explicit target pullback checks outside the parser's ternary support too.
        remaining=Counter({tuple(e):m for e,m in t["remaining"]})
        for e,m in remaining.items():
            x,y,*d=e
            moved=EMAIL_REDACTED(d)+shift[x]-shift[y]
            rec=u@(moved-shift[x]+shift[y])
            assert normalize((x,y,*rec))==e
            assert m>=1
            tar_checks+=m
            tar_out+=m*any(abs(v)>1 for v in moved)
        yield case,dict(pair_features=len(options),typed_features_in_chart=checks,typed_candidates_out=out,
                        typed_targets=tar_checks,typed_targets_out=tar_out)

def boundary_contracts():
    from scipy.optimize import linear_sum_assignment
    rng=np.random.default_rng(540043)
    left=bag(((0,1,1,0,0),(0,1,1,0,0),(0,0,-1,0,0)))
    same=bag(((0,0,1,0,0),(1,0,-1,0,0),(1,0,-1,0,0)))
    prior=bag(((0,1,1,0,0),))
    assert left==same and (same-prior)[0,1,1,0,0]==1
    assert len(set((u,v,*im) for u,v,images in candidates(("Na","Cl")) for im in images))==53
    
    logits=rng.normal(size=(128,));binary=rng.integers(0,2,size=len(logits))
    cost=lambda z,y:np.logaddexp(0,z)-z*y
    left=cost(logits,binary).sum()
    for _ in range(100):
        p=rng.permutation(len(logits));assert np.isclose(left,cost(logits[p],binary[p]).sum(),rtol=1e-14)
    a=rng.normal(size=(24,24))
    match=lambda x:x[linear_sum_assignment(x)].sum()
    original=match(a)
    for _ in range(100):
        assert np.isclose(original,match(a[:,rng.permutation(24)]),rtol=1e-14)
    # Same marginals, different probability of a two-edge combination.
    joint_a=np.array([.5,0,0,.5]);joint_b=np.array([0,.5,.5,0])
    states=np.array(((0,0),(1,0),(0,1),(1,1)))
    assert np.array_equal(joint_a@states,joint_b@states) and float(joint_a[-1])!=float(joint_b[-1])
    g=grammar()
    p=prefix_state(g,"Na Cl Na 0 1 +oo".split())
    for suffix in ("0 0 +oo","1 2 ooo","< <","", "1 2"):
        w=("Na Cl Na 0 1 +oo "+suffix).split()
        q=prefix_state(g,w[:p["index"]])
        actual=list((k,f) for k,f,_,_,_ in features(dict(q,condition=dict(system="cubic",eform=0))))
        expected=list((k,f) for k,f,_,_,_ in features(dict(p,condition=dict(system="cubic",eform=0))))
        assert actual==expected
    return dict(candidate_count_two_nodes=53,bce_permutations=100,hungarian_permutations=100,
                joint_counterexample=dict(marginals=[.5,.5],event_probabilities=[.5,0.]),feature_prefix_variants=5)

def checks():
    out=defaultdict(Counter)
    nr=0
    rng=np.random.default_rng(540043)
    for s,t in zip(readlines(OUT/"prefix_states.jsonl.gz"),readlines(OUT/"future_targets.jsonl.gz"),strict=True):
        assert s["key"]==t["key"] and set(s).isdisjoint(set(t)-{"key"})
        assert not s["partial"] and len(s["committed"])==s["event"]
        assert s["split"] in ("train","val")
        if s["kind"]=="CANONICAL_PROBE" and s["event"]==8 and s["split"]=="val" and nr<64:
            nr+=1
            for stage,c in transport_case(s,t,rng):
                for a,b in c.items():
                    out[stage][a]+=b
    dump(OUT/"contract_results.json",dict(prefix_transform_crystals=nr,contract={a:dict(b) for a,b in out.items()},unit=boundary_contracts(),status="PASS"))
    print("transforms", {a:dict(b) for a,b in out.items()},flush=True)

def main():
    coverage()
    checks()
    old=HOME54.parent/"P53_periodic_graph_relation_prediction"
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=old,check=True)
    before=(OUT/"p53_archive_before.sha256").read_text().split()[0]
    assert digest(old/"SHA256SUMS")==before
    (OUT/"p53_archive_after.sha256").write_text(f"{before}  {old.name}/SHA256SUMS\n")
    print("P53 sealed SHA unchanged.",flush=True)

if __name__=="__main__":
    main()
