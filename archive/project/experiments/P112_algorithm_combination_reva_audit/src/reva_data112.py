"""Recheck original geometry witnesses and build disjoint whole-edge view panels."""
from collections import Counter,defaultdict
import os,random
import numpy as np
from core112 import *
from equivalent_view_validator import TOKENS,verify,syntax,parse
from equivalence_validator import raw_fingerprint,reverse,slot_bijection
from data45 import BOS,EOS

def ids(s):return [BOS,*[TOKENS[w] for w in s.split()],EOS]
def token_hash(x):return text_sha(bytes(x).hex())

def old_checks():
    p=next(E.glob("P103_*"))/"manifests/P103_equivalent_view_manifest.csv"
    x=[r for r in rows(p) if r["split"]=="train" and r["usable_alt"]=="True"]
    assert len(x)==6904 and len({r["structure_id"] for r in x})==1734
    out=[]
    for j,r in enumerate(x):
        g,q=(parse(r[k]) for k in ("original_slices","view_slices"))
        assert g is not None and q is not None and g.space_group==q.space_group
        ss=tuple(json.loads(r["node_map"]))
        mm=json.loads(r["edge_slot_map"])
        assert sorted(ss)==list(range(len(q.elements))) and sorted(e[0] for e in mm)==list(range(len(q.edges)))
        assert len(g.edges)==len(mm) and len(g.elements)==len(ss) and [q.elements[k] for k in ss]==list(g.elements)
        for (a,b,*t),(k,sgn) in zip(g.edges,mm,strict=True):
            w=(ss[a],ss[b],*t)
            assert tuple(q.edges[k])==(w if sgn==1 else reverse(w)),(r["structure_id"],j,w)
        assert text_sha(r["view_slices"])==r["view_slices_sha256"]
        assert raw_fingerprint(g)==r["original_graph_sha256"] and raw_fingerprint(q)==r["view_graph_sha256"]
        out.append(dict(group=r["structure_id"],source_row=j,view_hash=r["view_slices_sha256"],projection="exact oriented edge-slot check",
                        prior_E3_status=r["E3_for_training"],same_length=len(r["original_slices"].split())==len(r["view_slices"].split())))
    emit(D/"legacy_view_witnesses.csv",out)
    return p,out

def samples(train,options,load,avoid):
    held=[]
    unsupported=[]
    for g, seq in options.items():
        r=train[g]; old=r["ids"]
        s=load[g]["original_slices"]; refs=parse(s)
        p=s.split(); n=len(refs.edges)*3
        if n<6:unsupported.append(g);continue
        head,tail=p[:-n],p[-n:]
        edges=[tail[j:j+3] for j in range(0,n,3)]
        rand=random.Random(int(key112("unseen-view",g)[:16],16))
        for tries in range(16):
            z=" ".join([*head,*(x for e in rand.sample(edges,len(edges)) for x in e)])
            got=ids(z); h=token_hash(got)
            if h in avoid or syntax(z)!="PASS":continue
            c=verify(s,z)
            assert c["level2_result"]=="CERTIFIED" and len(got)==len(old)
            avoid.add(h)
            held.append(dict(group=g,energy=r["energy"],system=r["system"],A0=old,A1=got,heldout_hash=h,seed_tries=tries+1))
            break
        else:unsupported.append(g)
    return held,unsupported

def main():
    check_pre()
    assert os.environ.get("CUDA_VISIBLE_DEVICES","")==""
    p,x=old_checks()
    input_path=next(E.glob("P81_*"))/"manifests/D20000_rows.json"
    contract=read(P104/"manifests/training_contract.json")
    checked(input_path,contract["dataset_asset_sha256"])
    checked(contract["source"]["path"],contract["source"]["sha"])
    data=read(input_path)
    train={a["group"]:a for a in data}
    assert len(train)==20000
    identity={r["structure_id"]:r for r in rows(P104/"manifests/P104_structure_identity_manifest.csv")}
    assert all(identity[g]["split"]=="train" for g in train)
    options=read(P104/"data/P104_training_views_token_ids.json")
    roster={r["structure_id"]:r for r in rows(P104/"manifests/P104_equivalence_admission.csv") if
         r["admission_status"] in ("ELIGIBLE_TRAIN","ELIGIBLE_HELDOUT_ONLY")}
    a=defaultdict(list)
    for r in rows(P104/"manifests/P104_equivalence_admission.csv"):
        rp=r["admission_status"]
        if rp not in ("ELIGIBLE_TRAIN","ELIGIBLE_HELDOUT_ONLY"):continue
        g=r["structure_id"]
        canonical,alt=r["original_slices"],r["alternative_slices"]
        assert r["original_sha256"]==text_sha(canonical) and r["alternative_sha256"]==text_sha(alt)
        q=verify(canonical,alt)
        assert q["c2"]=="PASS" and q["type"]=="EDGE_EVENT_PERMUTATION" and q["node_mapping"]==tuple(range(len(parse(alt).elements)))
        a[g].append(ids(alt))
    used={token_hash(r["ids"]) for r in data}
    ledger=[]
    for g,opts in options.items():
        v=train[g]["ids"]
        assert set(tuple(z) for z in opts)=={tuple(v),*(tuple(z) for z in a[g])}
        assert len(opts)==len({token_hash(z) for z in opts}) and all(len(y)==len(v) for y in opts)
        for i,y in enumerate(opts):
            used.add(token_hash(y))
            ledger.append(dict(group=g,view=i,tokens=len(y)-1,hash=token_hash(y),canonical=y==v))
    panels={}
    for sp in ("val","test"):
        panel=[]
        for g,r in sorted(roster.items()):
            if r["split"]!=sp:continue
            ori=ids(r["original_slices"]);z=identity[g]
            assert z["split"]==sp and g not in train
            assert token_hash(ori) not in used and all(token_hash(q) not in used for q in a[g])
            panel.append(dict(group=g,energy=float(z["formation_energy_eV_per_atom"]),system=z["crystal_system"],
                          A0=ori,A1=a[g][0]))
        panels[sp]=panel
    used.update(token_hash(y) for b in panels.values() for r in b for y in (r["A0"],r["A1"]))
    held,unsupported=samples(train,options,roster,used)
    assert len(held)>1000 and len({x["heldout_hash"] for x in held})==len(held)
    panels["seen_unseen"]=sorted(held,key=lambda r:key112("seen",r["group"]))[:512]
    for n,panel in panels.items():save(D/f"reva_{n}.json",panel)
    emit(D/"reva_view_index.csv",ledger)
    all_ids={r["original_cif_sha256"] for r in identity.values() if r["split"]=="train"}
    assert all(identity[d["group"]]["original_cif_sha256"] not in all_ids for dd in (panels["val"],panels["test"]) for d in dd)
    for s in (11200,11201,11202,11203):
        order=np.concatenate([np.random.default_rng(int(key112(s,"train-order",i)[:16],16)).permutation(len(data)) for i in range(2)])
        np.save(M/f"reva_tape_{s}.npy",order.reshape(1250,32))
    save(M/"reva_lock.json",dict(status="PASS",historical=sha(p),historical_rows=len(x),derived_view_groups=len(options),
        view_train_rows=len(ledger),generated_heldout=len(held),groups_without_extra_view=unsupported,
        counts={k:len(v) for k,v in panels.items()},identity_sha=sha(P104/"manifests/P104_structure_identity_manifest.csv"),
        known_leakage_and_split=read(P104/"data/leakage.json"),weights=contract["source"],dataset=str(input_path),dataset_sha=sha(input_path),
        train_views_sha=sha(P104/"data/P104_training_views_token_ids.json"),
        tapes={str(s):sha(M/f"reva_tape_{s}.npy") for s in (11200,11201,11202,11203)},
        panels={n:sha(D/f"reva_{n}.json") for n in panels},scope_sha=sha(M/"reva_free_generation_scope.md")))
    print({k:len(v) for k,v in panels.items()},len(held),len(unsupported),flush=True)
if __name__=="__main__":main()
