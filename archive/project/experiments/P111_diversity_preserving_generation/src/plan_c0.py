from collections import Counter,defaultdict
from functools import lru_cache
from io111 import *
import math
from benchmark import p16
from semantic_prefix_aligner import scan

def composition(atoms):
    count=Counter(atoms)
    divisor=math.gcd(*count.values())
    return tuple(sorted((s,n//divisor) for s,n in count.items()))

def main():
    old=E/"P109_frozen_same_state_prediction"
    lock=read(old/"manifests/pair_lock.json")
    for q in lock["manifest_inputs"]:
        assert sha(q["path"])==q["sha256"]
    cfg=read(M/"identity.json")["config"]
    grammar=p16.p15.Grammar(read((W/cfg["files"]["vocabulary"]).resolve()))
    eos=grammar.stoi["<"]
    IDs,materials,shas,comps=set(),set(),set(),set()
    for stage in ("pilot","validation","test"):
        for row in read(M/f"{stage}_targets.json"):
            IDs.add(row["target_id"]);materials.add(row["material_id"]);shas.add(row["cif_sha256"])
            comps.add(composition(row["atom_symbols"]))
    for q in lock["planned"].values():
        f=old/q["path"];assert sha(f)==q["sha256"]
        for row in read(f):
            IDs.add(row["structure_id"]);materials.add(row["material_id"]);shas.add(row["structure_sha256"])
            seen=list(scan(grammar,tuple(row["A"])+(eos,),require_legal=False))
            if seen and seen[-1].atoms:comps.add(composition(seen[-1].atoms))
    info={r["structure_id"]:r for r in rows(V/"manifests/P104_structure_identity_manifest.csv")}
    members=defaultdict(list)
    for r in rows(W/"manifests/P108_prefix_group_manifest.csv"):
        if r["panel"]=="P104" and r["type"]=="same_structure_equivalent" and r["split"]=="val" and int(r["next_token"])==eos:
            members[r["group_id"]].append(r)
    admitted=defaultdict(dict)
    canonical={}
    for r in rows(V/"manifests/P104_equivalence_admission.csv"):
        if r["split"]!="val" or r["admission_status"]!="ELIGIBLE_HELDOUT_ONLY":continue
        assert (r["level2_result"],r["type"],r["c2"])==("CERTIFIED","EDGE_EVENT_PERMUTATION","PASS")
        for k in ("original","alternative"):
            s=r[k+"_slices"]; h=text_sha(s);assert h==r[k+"_sha256"]
            admitted[r["structure_id"]][h]=tuple(grammar.stoi[t] for t in s.split())+(eos,)
        canonical[r["structure_id"]]=r["original_sha256"]
    @lru_cache(maxsize=100)
    def states(i,h):
        return {x.position:x for x in scan(grammar,admitted[i][h])}
    candidates=[]; exclusions=Counter(); considered=set()
    for gid,rr in sorted(members.items(),key=lambda pair: key("C0/order",pair[0])):
        i=rr[0]["structure_id"]
        ident=info[i]
        considered.add(i)
        if i in IDs or ident["material_id"] in materials or ident["original_cif_sha256"] in shas:
            exclusions["historical_or_main_identity"]+=1
            continue
        o=canonical.get(i)
        aa=next((r for r in rr if r["view"]==o),None)
        bb=next((r for r in sorted(rr,key=lambda x:key("C0/view",gid,x["view"])) if r["view"]!=o),None)
        if aa is None or bb is None:continue
        for f in ("position","nodes","phase","condition","graph_sha256","material_id","structure_id","legal"):
            assert aa[f]==bb[f]
        pos=int(aa["position"])
        sa,sb=(states(i,z["view"])[pos] for z in (aa,bb))
        a,b=(admitted[i][r["view"]][:pos] for r in (aa,bb))
        if len(sa.legal)<2:continue
        assert a!=b and Counter(a)==Counter(b)
        assert sa.graph_key()==sb.graph_key() and sa.graph_digest==sb.graph_digest==aa["graph_sha256"]
        assert sa.legal==sb.legal==tuple(json.loads(aa["legal"]))
        assert aa["prefix_sha256"]==sa.history and bb["prefix_sha256"]==sb.history
        co=composition(sa.atoms)
        if co in comps:
            exclusions["associated_composition"]+=1
            continue
        comps.add(co);IDs.add(i);materials.add(ident["material_id"]);shas.add(ident["original_cif_sha256"])
        candidates.append(dict(group_id=gid,structure_id=i,material_id=ident["material_id"],split="val_disjoint",
            A=a,B=b,condition=json.loads(aa["condition"]), legal=list(sa.legal),position=pos,reference_next_type="EOS",
            phase=aa["phase"],A_prefix_sha256=sa.history,B_prefix_sha256=sb.history,graph_sha256=sa.graph_digest,
            cif_sha256=ident["original_cif_sha256"],composition=co,reference_gap=None,reconstruction_seed=int(key("C0/p96",i)[:8],16)))
    save(M/"C0_candidates.json",candidates)
    save(M/"C0_census.json",dict(considered_structures=len(considered), considered_groups=len(members),eligible=len(candidates),
             nonoverlap=["structure","material","original CIF SHA","reduced composition"],exclusions=exclusions))
    print(read(M/"C0_census.json"),flush=True)

if __name__=="__main__":main()
