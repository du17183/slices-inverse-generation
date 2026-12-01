"""Non-EOS history audit and fresh exact edge permutations, excluding each future from model input."""
from collections import Counter,defaultdict
from functools import lru_cache
import os
import sys
import time
import numpy as np
from io110 import *
from plan110 import key

PHASES=[(.15,.35,"early"),(.40,.60,"middle"),(.65,.85,"late")]

def prepare():
    from benchmark import p16
    from semantic_prefix_aligner import scan
    cfg=read(M/"plan.json")
    assert protocol()==cfg["protocol_sha256"]
    g=p16.p15.Grammar(read(cfg["source_vocabulary"]))
    vocab=g.stoi
    eos=vocab["<"]
    by=defaultdict(list)
    canonical={}
    views=defaultdict(dict)
    for row in rows(V/"manifests/P104_equivalence_admission.csv"):
        if row["admission_status"] not in {"ELIGIBLE_TRAIN","ELIGIBLE_HELDOUT_ONLY"}:continue
        assert row["level2_result"]=="CERTIFIED" and row["type"]=="EDGE_EVENT_PERMUTATION"
        sid=row["structure_id"]
        for tag in ("original","alternative"):
            st=row[tag+"_slices"]
            d=digest(st)
            assert d==row[tag+"_sha256"]
            views[sid][d]=[vocab[x] for x in st.split()]
            if tag=="original":
                if sid in canonical:assert canonical[sid]==d
                canonical[sid]=d
    for r in rows(W/"manifests/P108_prefix_group_manifest.csv"):
        if r["type"]=="same_structure_equivalent":by[r["group_id"]].append(r)
    assert len(by)==5201
    buckets=defaultdict(lambda:defaultdict(list))
    exclusions=Counter()
    for gid,v in by.items():
        if any(int(x["next_token"])==eos for x in v):continue
        one=v[0]
        sid=one["structure_id"]
        a=next((x for x in v if x["view"]==canonical[sid]),None)
        b=next((x for x in sorted(v,key=lambda x:key(gid,x["view"])) if x["view"]!=canonical[sid]),None)
        if a is None or b is None:
            exclusions["no_original"]+=1;continue
        allowed=read_json(a["legal"])
        if len(allowed)<2:
            exclusions["singleton"]+=1;continue
        i=int(a["position"])
        aa,bb=(views[sid][x["view"]][:i] for x in (a,b))
        assert tuple(sorted(aa))==tuple(sorted(bb)) and aa!=bb
        pre=[list(scan(g,x+[int(r["next_token"])],lambda pos,*args:pos==i))[-1] for x,r in ((aa,a),(bb,b))]
        assert pre[0].graph_key()==pre[1].graph_key()
        assert pre[0].graph_digest==a["graph_sha256"]==b["graph_sha256"]
        assert pre[0].legal==pre[1].legal==tuple(allowed)
        r=dict(group_id=gid,structure_id=sid,split=a["split"],position=i,phase=a["phase"],A=aa,B=bb,
          condition=read_json(a["condition"]),legal=allowed,A_next=int(a["next_token"]),B_next=int(b["next_token"]),
          source="P108 historical exact matched group")
        buckets[a["split"]][sid].append(r)
    def history(s,n=None):
        pool=sorted(buckets[s],key=lambda j:key("old",j))
        return [min(buckets[s][j],key=lambda q:key("event",q["group_id"])) for j in pool[:n]]
    plans={"history_pilot":history("train",48)+history("val",7),"history_test":history("test")}
    errors=[]
    for stage in ("pilot","test"):
        orig=read(M/f"{stage}_pairs.json")
        if stage=="pilot":orig=sorted(orig,key=lambda r:key("fresh_pilot",r["structure_id"]))[:48]
        fresh=[]
        for ix,r in enumerate(sorted(orig,key=lambda r:key("fresh_bin",r["structure_id"]))):
            sid=r["structure_id"]
            full=views[sid][canonical[sid]]+[eos]
            frames=list(scan(g,full))
            done=sum(count for _,count in frames[-1].edges)
            valid=False
            for band in (PHASES[ix%3],):
                lo,hi,band_id=band
                choices=[]
                for snap in frames:
                    n=sum(count for _,count in snap.edges)
                    i=snap.position
                    if snap.role=="edge" and 2<=n<done and lo<=n/done<=hi and full[i]!=eos and len(snap.legal)>1:
                        choices.append((key(sid,"position",i),snap,n))
                for _,a,n in sorted(choices,key=lambda t:t[0]):
                    at=a.position
                    start=at-3*n
                    edges=[tuple(full[k:k+3]) for k in range(start,at,3)]
                    if len(set(edges))<2:continue
                    rng=np.random.Generator(np.random.PCG64DXSM(int(key("fresh",sid,at)[:32],16)))
                    perm=rng.permutation(n).tolist()
                    order=[edges[k] for k in perm]
                    if order==edges:order=edges[1:]+edges[:1]
                    assert Counter(edges)==Counter(order) and order!=edges
                    b=full[:start]+[j for edge in order for j in edge]
                    try:
                        new=list(scan(g,b+full[at:],lambda step,*args:step in (at,len(full)-1)))
                        assert len(new)==2
                        at_new,end_new=new
                        assert (a.graph_key(),a.legal)==(at_new.graph_key(),at_new.legal)
                        assert frames[-1].graph_key()==end_new.graph_key()
                    except (ValueError,AssertionError):
                        continue
                    fresh.append(dict(group_id="fresh_"+key(sid,at)[:16],structure_id=sid,split=r["split"],position=at,
                         phase="edge",A=full[:at],B=b,condition=r["condition"],legal=list(a.legal),A_next=full[at],
                         B_next=full[at],band=band_id,progress=n/done,
                         source="new P110 exact prefix-only complete-edge permutation"))
                    valid=True
                    break
            if not valid:errors.append(dict(stage=stage,structure_id=sid,band=PHASES[ix%3][2],reason="no legal group in assigned region"))
        plans[f"fresh_{stage}"]=fresh
    for label,plan in plans.items():
        assert plan and len(plan)==len({r["structure_id"] for r in plan})
        save(M/f"non_eos_{label}.json",plan)
    if errors:emit(M/"non_eos_fresh_exclusions.csv",errors)
    save(M/"non_eos_lock.json",dict(protocol_sha256=protocol(),
         histories_eligible={s:len(v) for s,v in buckets.items()},history_exclusions=exclusions,
         panels={s:dict(n=len(v),sha256=sha(M/f"non_eos_{s}.json"),bins=Counter(r.get("band","historical") for r in v))
                 for s,v in plans.items()},fresh_excluded=len(errors)))
    print(read(M/"non_eos_lock.json"),flush=True)

def read_json(v):
    import json
    return json.loads(v)

def run():
    import torch
    from inference.locked_entrypoint import load_frozen_inputs
    from benchmark import tensor_inputs
    from analyze_pairs import measures,bootstrap
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    t0=time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    lock=read(M/"non_eos_lock.json")
    assert lock["protocol_sha256"]==protocol()
    model,g,c=load_frozen_inputs()
    start_rng=torch.random.get_rng_state().clone()
    bos,eos=g.stoi[">"],g.stoi["<"]
    done={}
    allrows=[]
    for label in ("history_pilot","fresh_pilot","history_test","fresh_test"):
        if label.endswith("test"):
            check=done[label.replace("test","pilot")]
            assert check["aa_logits_bitwise"] and check["n"]>0
        p=M/f"non_eos_{label}.json"
        assert sha(p)==lock["panels"][label]["sha256"]
        a=sorted(read(p),key=lambda r:(r["position"],r["group_id"]))
        traces=[]
        with torch.inference_mode(),torch.autocast("cpu",enabled=False):
            for k in range(0,len(a),8):
                b=a[k:k+8]
                widths=[row["position"]+1 for row in b]
                props,sym=tensor_inputs([dict(condition=r["condition"][0],target_system=r["condition"][1]) for r in b],g,torch.device("cpu"))
                result=[]
                for arm in ("A","A","B"):
                    x=torch.tensor([[bos]+r[arm]+[eos]*(max(widths)-l) for r,l in zip(b,widths,strict=True)])
                    result.append(model(x,prop=props,sym=sym)[0][torch.arange(len(b)),torch.tensor(widths)-1].numpy())
                traces.append(np.stack(result,axis=1))
        out=np.concatenate(traces)
        aa=np.array_equal(out[:,0],out[:,1])
        assert aa and np.isfinite(out).all() and len(out)==len(a)
        savefile=D/f"non_eos_{label}_logits.npz"
        np.savez_compressed(savefile,logits=out,group_id=np.array([r["group_id"] for r in a]),arm=np.array(["A1","A2","B"]))
        t=[]
        for r,x in zip(a,out):
            z=x.astype(float)
            idx=r["legal"]
            m=measures(z[0,idx],z[2,idx])
            t.append(dict(panel=label,group_id=r["group_id"],structure_id=r["structure_id"],position=r["position"],split=r["split"],
                          phase=r["phase"],band=r.get("band"),progress=r.get("progress"),legal_JS=m[0],
                          raw_JS=measures(z[0],z[2])[0],legal_symmetric_KL=m[1],top1_agreement=m[2]))
        d={b:bootstrap([r["legal_JS"] for r in t if r["band"]==b],[r["split"] for r in t if r["band"]==b])
           for b in sorted({r["band"] for r in t if r["band"] is not None})}
        v=bootstrap([r["legal_JS"] for r in t],[r["split"] for r in t])
        done[label]=dict(n=len(a),aa_logits_bitwise=aa,primary=v,by_band=d,raw_path=str(savefile.relative_to(H)),
                          raw_sha256=sha(savefile),checkpoint_sha256=c.checkpoint_sha256,
                          earliest=min(r["position"] for r in a),latest=max(r["position"] for r in a))
        allrows.extend(t)
        print(label,done[label],flush=True)
    assert torch.equal(start_rng,torch.random.get_rng_state())
    save(D/"non_eos_summary.json",dict(panel=done,seconds=time.monotonic()-t0,cpu_rng_unchanged=True))
    emit(D/"non_eos_results.csv",allrows)

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    else:run()
