from collections import Counter,defaultdict
import math
from io111 import *

def prepare():
    from benchmark import p16
    from semantic_prefix_aligner import scan
    cfg=read(W/"inference/scheduler_config.json")
    model=(W/cfg["files"]["checkpoint"]).resolve()
    voc=(W/cfg["files"]["vocabulary"]).resolve()
    assert sha(model)==cfg["service"]["checkpoint_sha256"] and sha(voc)==cfg["service"]["vocabulary_sha256"]
    vocabulary=read(voc);g=p16.p15.Grammar(vocabulary)
    src26=E/"P26_dataset_reconstruction/reports/P26_dataset_A_manifest.csv"
    index={r["Group_ID"]:r for r in rows(src26)}
    b81=E/"P81_supervised_data_scaling/manifests/P81_supervised_data_manifest.csv"
    anchor={r["structure_identity"]:r for r in rows(b81) if r["admitted_train"]=="True" and
            r["c2_replay"]=="PASS"}
    official={}
    by=defaultdict(dict); bad=Counter()
    for p in rows(V/"manifests/P104_structure_identity_manifest.csv"):
        k=p["structure_id"]
        if p["split"]=="train":
            if k not in anchor:continue
            z=anchor[k]
            if p["original_cif_sha256"]!=z["original_cif_sha256"] or p["material_id"]!=z["material_id"]:
                bad["unbound_train"]+=1;continue
            src=z["original_cif_path"]
            if src not in official:official[src]=rows(P/src)
            ex=official[src][int(z["original_cif_row_0based"])]
            if ex["material_id"]!=z["material_id"] or abs(float(ex["band_gap"])-float(z["band_gap"]))>1e-9:
                bad["unbound_raw_train_label"]+=1;continue
            o={"Band_Gap_eV":ex["band_gap"],"CIF_SHA256":z["original_cif_sha256"],"CIF":ex["cif"],
               "Source_Material_IDs":z["material_id"],"Split":"train","Formation_Energy_eV_per_atom":ex["formation_energy_per_atom"],
               "SLICES":z["slices"]}
        else:
            if k not in index:continue
            o=index[k]
        condition=float(p["formation_energy_eV_per_atom"])
        label=o["Band_Gap_eV"]
        if not label or not math.isfinite(float(label)):
            bad["no_bandgap"]+=1;continue
        if p["original_cif_sha256"]!=o["CIF_SHA256"] or text_sha(o["CIF"])!=o["CIF_SHA256"]:
            bad["cif_mismatch"]+=1;continue
        if p["material_id"] not in o["Source_Material_IDs"].replace(";"," ").replace(","," ").split():
            bad["material_mismatch"]+=1;continue
        if o["Split"]!=p["split"] or abs(float(o["Formation_Energy_eV_per_atom"])-condition)>1e-10:
            bad["split_or_eform_mismatch"]+=1;continue
        text=o["SLICES"];raw=text.split()
        if text_sha(text)!=p["slices_sha256"]:
            bad["tokens_hash_mismatch"]+=1;continue
        try:
            ids=[g.stoi[t] for t in raw]
            state=next(v for v in scan(g,ids+[g.stoi["<"]]) if v.role=="second")
            assert raw[state.position-1].isdigit()
            # Reuse the known atom/header segment, fixing only the first endpoint.
            prompt=ids[:state.position-1]+[g.stoi["0"]]
            f=list(scan(g,prompt+[g.stoi["0"]]))
            if f[-1].role!="second" or f[-1].edges or tuple(f[-1].atoms)!=tuple(state.atoms):
                raise ValueError("prompt is not an edgeless atom declaration with an open first endpoint")
            symbols=list(state.atoms)
            if not (2<=len(symbols)<=20):raise ValueError("node count")
            comp=" ".join(f"{s}:{n/math.gcd(*Counter(symbols).values()):.0f}" for s,n in sorted(Counter(symbols).items()))
        except (ValueError,StopIteration,IndexError,KeyError,AssertionError):
            bad["unavailable_exact_prompt"]+=1;continue
        rank=key("comp_rep",p["split"],p["material_id"],o["CIF_SHA256"])
        row=dict(target_id=k,material_id=p["material_id"],cif_sha256=o["CIF_SHA256"],split=p["split"],composition=comp,
             atom_symbols=symbols,system=p["crystal_system"],target=condition,reference_gap=float(label),prompt=prompt,
             prompt_sha256=key("prompt",*prompt),reference_slices_sha256=p["slices_sha256"],
             ranking_hash=rank,reconstruction_seed=int(key("p96",k)[:8],16))
        seen=by[p["split"]]
        if comp not in seen or row["ranking_hash"]<seen[comp]["ranking_hash"]:seen[comp]=row
    picked={}; used=set(); identities=set()
    for split,stage,n in [("test","test",238),("val","validation",64),("train","pilot",64)]:
        eligible=[r for r in by[split].values() if r["composition"] not in used and
                  r["cif_sha256"] not in identities and r["material_id"] not in identities]
        picked[stage]=sorted(eligible,key=lambda r:key("roster",stage,r["target_id"]))[:n]
        for r in picked[stage]:
            used.add(r["composition"]);identities.update((r["cif_sha256"],r["material_id"]))
    print("Available", {k:len(v) for k,v in by.items()}, "picked", {k:len(v) for k,v in picked.items()}, "excluded", bad, flush=True)
    assert len(picked["pilot"])==len(picked["validation"])==64 and len(picked["test"])>=64
    roster=[x for p in picked.values() for x in p]
    assert all(len({x[f] for x in roster})==len(roster) for f in ("target_id","material_id","cif_sha256","composition","reconstruction_seed"))
    lock={}
    for k,v in picked.items():
        dest=M/(k+"_targets.json");save(dest,v)
        lock[k]=dict(count=len(v),sha256=sha(dest))
    save(M/"identity.json",dict(protocol=protocol(),model=model.as_posix(),config=cfg,rosters=lock,source=dict(
         p26=str(src26),p26_sha256=sha(src26),p81=sha(b81),raw_train_files={f:sha(P/f) for f in official},p104=sha(V/"manifests/P104_structure_identity_manifest.csv"),
         P110_verification=sha(Q/"manifests/verification.json"),P109_B2=sha(E/"P109_frozen_same_state_prediction/b2/device_completion.json")),
         exclusions=bad,per_split_available={k:len(v) for k,v in by.items()},total_cap_gpu_s=2340))
    print(read(M/"identity.json"),flush=True)
if __name__=="__main__":prepare()
