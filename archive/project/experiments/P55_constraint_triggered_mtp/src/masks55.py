"""Rebuild source-accurate C2 masks. Rule attribution is overlapping by design."""
from collections import Counter
import sys
import time

import numpy as np

from constraints import Grammar,State
from io27 import STOI,VOCAB,EOS,WINDOW
from mask30 import Masks,Prefix
from common55 import DATA,PHASES,ROLES,RULES,dump,iterrows

L=len(VOCAB)
W=(L+7)//8
SCHEMA=("role","phase","n","edges","covered","uncovered","budget","min_closure","valid_n","u","v",
        "unique_elements","target","future","allowed_target","actual_eos","complete_before")

class MasksAudit:
    def __init__(self):
        self.grammar=Grammar(STOI)
        self.impl=Masks(self.grammar)
        self.all=set(range(L))
        self.atom=set(self.impl.atom_ids)
        self.ref=set(self.impl.index_ids)
        self.images=set(self.impl.edge_ids)
        self.element_ids={v:i for i,v in enumerate(sorted(self.atom))}
        self.cache={}
        self.simple_checks=0
        self.syntax_hits=Counter()
        self.ref_checks=0

    def source_masks(self,s,budget):
        exact=tuple(self.impl.allowed_ids(s,budget))
        key=(self.impl.keys(s),tuple(sorted(exact)))
        if key in self.cache: return self.cache[key]
        actual=set(exact)
        max_budget=set(self.impl.allowed_ids(s,WINDOW+1024))
        budget_loss=max_budget-actual
        phase=s.phase
        phase_ref=phase in ("atoms","edge","second")
        phase_img=phase=="image"
        if phase=="header":
            type_allow={STOI[w] for w in self.grammar.header_children[s.header]}
            if s.header in self.grammar.headers:
                type_allow|=self.atom
        elif phase_ref:
            type_allow=self.ref | (self.atom if phase=="atoms" else set())
        elif phase_img:
            type_allow=self.images
        elif phase=="ended":
            type_allow={EOS}
        else:
            type_allow=set()
        lexical=self.all-type_allow-{EOS}
        ref={self.impl.index_ids[i] for i in range(s.n,len(self.impl.index_ids))} if phase_ref else set()
        cap=self.atom if phase=="atoms" and s.n>=len(self.ref) else set()
        endpoint=set(ref)|cap| (budget_loss&self.ref if phase_ref else set())
        coverage=({EOS} if phase=="edge" and s.n>len(s.covered) else set())| (
            budget_loss if phase in ("atoms","edge","second","image") else set())
        category=(lexical,ref,endpoint,lexical if phase_img else set(),coverage,budget_loss,
                  {EOS} if EOS not in actual else set())
        bad=self.all-actual
        assert set.union(*(set(x) for x in category))==bad,(s.phase,s.n,actual,category)
        keep=np.zeros(L,dtype=bool);keep[list(actual)]=True
        separate=np.array([[i in chosen for i in range(L)] for chosen in category],dtype=bool)
        cuts=self.impl.cutoffs(self.impl.keys(s))
        minb=min((c for c,ids in cuts if ids),default=-1)
        packed=(keep,np.packbits(keep,bitorder="little"),np.packbits(separate,axis=-1,bitorder="little"),minb)
        if len(self.cache)>60000: self.cache.clear()
        self.cache[key]=packed
        return packed

    def role(self,state,target):
        if target==EOS: return ROLES.index("EOS")
        if state.phase=="header":
            if target in self.atom and state.header in self.grammar.headers:
                return ROLES.index("NODE")
            return ROLES.index("HEADER")
        if state.phase=="atoms":
            return ROLES.index("NODE" if target in self.atom else "U")
        return ROLES.index({"edge":"U","second":"V","image":"PERIOD"}.get(state.phase,"UNKNOWN"))

    def sequence(self,record,pos,legal,rules,chem):
        seq=record["ids"]
        assert seq[0]==STOI[">"] and EOS not in seq[1:-1]
        s=Prefix(self.grammar)
        seen=set(); edges=0
        molecule=np.zeros(len(self.atom),dtype=bool)
        eos_rejected=[];first_empty=None;actual_excluded=0;teacher_diff=0
        for t,target in enumerate(seq[1:]):
            valid,packed,bits,mmin=self.source_masks(s,WINDOW-t)
            if first_empty is None and not valid.any(): first_empty=t
            if not valid[EOS] and first_empty is None: eos_rejected.append(t)
            phase=PHASES.index(s.phase)
            role=self.role(s,target)
            if "roles" in record:
                historical=record["roles"][t]
                if historical!=role:
                    teacher_diff+=1
                    # Header-free vs encoded structures must use identical routed tokens.
                    self.syntax_hits[f"{ROLES[historical]}=>{ROLES[role]}"]+=1
            if t%41==0:
                independent=State(self.grammar)
                for tid in seq[1:t+1]: independent.append(VOCAB[tid])
                expected={STOI[w] for w in independent.allowed(WINDOW-t,2)}
                assert expected==set(np.flatnonzero(valid))
                assert independent.phase==s.phase
                assert s.n==independent.n and s.covered==independent.covered
                self.ref_checks+=1
            if not valid[target]: actual_excluded+=1
            pos[t]=[role,phase,s.n,edges,len(s.covered),s.n-len(s.covered),WINDOW-t,mmin,int(valid.sum()),
                    -1 if s.u is None else s.u,-1 if s.v is None else s.v,len(seen),target,
                    seq[t+2] if t+2<len(seq) else -1,int(valid[target]),int(target==EOS),
                    int(s.phase=="edge" and s.n==len(s.covered))]
            legal[t]=packed;rules[t]=bits;chem[t]=np.packbits(molecule,bitorder="little")
            old=s.phase
            s.append(VOCAB[target])
            if s.phase=="atoms" and target in self.atom:
                seen.add(target)
                molecule[self.element_ids[target]]=True
            edges+=int(old=="image" and s.phase=="edge")
        if record.get("dec")=="C2":
            assert eos_rejected==record["historical_eos_rejected"],record["key"]
            assert record["historical_dead"]==first_empty,record["key"]
            assert len(pos)==record["historical_masked"]+(first_empty is not None),record["key"]
            assert actual_excluded==int(first_empty is not None),record["key"]
        return dict(key=record["key"],first_empty=first_empty,actual_excluded=actual_excluded,
                    teacher_role_disagreement=teacher_diff)

def main(name):
    start=time.perf_counter()
    rows=list(iterrows(DATA/f"{name}_manifest.jsonl.gz"))
    lengths=[len(x["ids"])-1 for x in rows]
    offsets=np.r_[0,np.cumsum(lengths)]
    a=MasksAudit()
    positions=np.empty((offsets[-1],len(SCHEMA)),dtype=np.int16)
    legal=np.empty((offsets[-1],W),dtype=np.uint8)
    reasons=np.empty((offsets[-1],len(RULES),W),dtype=np.uint8)
    composition=np.empty((offsets[-1],(len(a.atom)+7)//8),dtype=np.uint8)
    results=[]
    for j,r in enumerate(rows):
        s=slice(offsets[j],offsets[j+1])
        results.append(a.sequence(r,positions[s],legal[s],reasons[s],composition[s]))
    path=DATA/f"{name}_masks.npz"
    part=DATA/f"{name}_masks.partial.npz"
    np.savez_compressed(part,keys=np.array([x["key"] for x in rows]),offsets=offsets,
        positions=positions,legal=legal,reasons=reasons,composition=composition)
    part.replace(path)
    dump(DATA/f"{name}_mask_audit.json",dict(name=name,requests=len(rows),positions=int(offsets[-1]),
        source_legacy_crosschecks=a.ref_checks,seconds=time.perf_counter()-start,element_ids=a.element_ids,
        schema=SCHEMA,roles=ROLES,phases=PHASES,rules=RULES,syntax_differences=dict(a.syntax_hits),
        excluded_targets=sum(r["actual_excluded"] for r in results)))
    print(name,len(rows),int(offsets[-1]),a.ref_checks,dict(a.syntax_hits),flush=True)

if __name__=="__main__":
    main(sys.argv[1])
