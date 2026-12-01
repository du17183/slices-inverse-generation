"""Causal parser contract. Complete-graph labels are built through a separate API."""
from collections import Counter
import json

import numpy as np

from constraints import Grammar
from mask30 import Masks, Prefix
from prefix_graph import PrefixGraph
from common53 import DATA, ROOT, dump, readlines, textsha, writer
from graph53 import SIGNS, bag

VOCAB=ROOT/"experiments/baseline_joint_seed42/vocab.json"
EVENTS=(2,8,16)

def grammar():
    if not VOCAB.exists():
        from pathlib import Path
        candidates=list((ROOT/"data").glob("**/*vocab*.json"))
        candidates=[x for x in candidates if x.is_file() and "mattergpt" in x.name.lower()]
        if len(candidates)==1:
            from common53 import load
            return Grammar(load(candidates[0])["stoi"])
        raise FileNotFoundError((VOCAB,candidates))
    from common53 import load
    return Grammar(load(VOCAB)["stoi"])

class Reader:
    def __init__(self,g):
        self.g=g
        self.graph=PrefixGraph(g,distances=False)
        self.c2=Prefix(g)
        self.rule=Masks(g)
        self.words=[]
        self.graph.feed(">")
    def feed(self,w):
        self.words.append(w)
        role=self.graph.feed(w)
        if role.role!="PAD" and self.c2.phase not in ("unknown","ended"):
            self.c2.append(w)
        return role
    def snapshot(self):
        q=self.graph
        adj=tuple((u,v,*(SIGNS[k] for k in a)) for u,v,a in q.edges)
        assert q.phase==self.c2.phase and q.current_cov==self.c2.covered and q.lex.keys==self.c2.keys
        if q.phase=="unknown":
            raise ValueError("invalid prefix")
        mask=self.rule.allowed_ids(self.c2,415-len(self.words))
        return dict(tokens=[self.g.stoi[w] for w in self.words],phase=q.phase,symbols=q.symbols.copy(),
          committed=adj,coverage=sorted(q.current_cov),partial=q.partial,components=q.components,
          index=len(self.words),legal_ids=mask,c2_eos=q.c2_eos)

def prefix_state(g,words):
    p=Reader(g)
    for word in words:
        p.feed(word)
    return p.snapshot()

def target(edges,p):
    former=bag(p["committed"])
    all_edges=bag(edges)
    assert not former-all_edges
    return sorted((all_edges-former).items())

def commit_events(g,body,expected_edges):
    p=Reader(g)
    found={}
    complete=[]
    for word in body.split():
        event=p.feed(word)
        if event.role=="PeriodicEdgeLabel":
            k=len(p.graph.edges)
            if k in EVENTS:
                found[k]=p.snapshot()
        if event.role=="invalid":
            raise ValueError("unobserved-in-grammar body token")
    end=p.snapshot()
    assert end["phase"]=="edge" and end["committed"]==tuple(map(tuple,expected_edges))
    return found,end

def tail_checks(g,body,observations):
    words=body.split()
    count=0
    for k,p in observations.items():
        n=p["index"]
        tail=words[n:]
        if not tail:
            continue
        variants=(words[:n],words[:n]+tail[:3],words[:n]+list(reversed(tail)),words[:n]+["<","<"],
                  words[:n]+["0","0","ooo"]+tail[3:])
        for x in variants:
            assert prefix_state(g,x[:n])==p
            count+=1
    return count

def fixtures(g):
    cases={}
    for text in ("Na Cl", "Na Cl 0", "Na Cl 0 1", "Na Cl 0 1 +oo",
                 "Na Cl Na 0 1 +oo","Na Cl 0 1 +oo <","Na Cl 0 1 +oo < <"):
        p=prefix_state(g,text.split())
        n=int("+oo" in text)
        assert len(p["committed"])==n
        if text.endswith("0"):
            assert p["partial"]==(0,)
        if text.endswith("1"):
            assert p["partial"]==(0,1)
        if text.endswith("<"):
            assert p["phase"]=="ended"
        cases[text]=p
    assert not cases["Na Cl Na 0 1 +oo"]["c2_eos"]
    assert cases["Na Cl 0 1 +oo"]["c2_eos"]
    for text in ("Na Cl 0 9 +oo", "Na Cl 0 1 xyz"):
        try:
            prefix_state(g,text.split())
        except ValueError:
            cases[text]="REJECT"
        else:
            raise AssertionError(text)
    x=prefix_state(g,"Na Cl 0 1 +oo".split())
    _,y=commit_events(g,"Na Cl 0 1 +oo 0 1 ooo",((0,1,1,0,0),(0,1,0,0,0)))
    assert target(y["committed"],x)!=target(x["committed"],x)
    return cases

def main():
    g=grammar()
    results=fixtures(g)
    checked=0; label_changes=0; views_checks=0; aligned_features=0
    canon={}
    counters=Counter()
    with writer(DATA/"prefix_state_manifest.jsonl.gz") as pf,writer(DATA/"future_relation_targets.jsonl.gz") as tf:
        for r in readlines(DATA/"graphs_and_witnesses.jsonl.gz"):
            if r["status"] not in ("CANONICAL_PROBE","UNIQUE"):
                continue
            states,end=commit_events(g,r["body"],r["edges"])
            if r["status"]=="CANONICAL_PROBE":
                canon[r["group"]]=states
            else:
                views_checks+=1
                for s in r["events"]:
                    if s["same_committed"]:
                        k=s["k"]; a=canon[r["group"]][k]; b=states[k]; m=r["alt_to_canonical"]
                        assert tuple(a["symbols"][m[i]] for i in range(len(m)))==tuple(b["symbols"])
                        assert bag(a["committed"])==bag((m[e[0]],m[e[1]],*e[2:]) for e in b["committed"])
                        assert a["phase"]==b["phase"]=="edge"
                        aligned_features+=1
            for k,s in states.items():
                labels=target(r["edges"],s)
                key=f"{r['group']}:{r['view']}:{k}"
                inp=dict(key=key,group=r["group"],split=r["split"],view=r["view"],event=k,**s)
                p=dict(key=key,remaining=labels,final_nodes=len(end["symbols"]),final_edges=len(end["committed"]),
                       full_tokens=end["index"],final_components=end["components"])
                pf.write(json.dumps(inp)+"\n")
                tf.write(json.dumps(p)+"\n")
                counters[r["status"]]+=1
                if labels:
                    assert target(s["committed"],s)!=labels
                    label_changes+=1
            checked+=tail_checks(g,r["body"],states)
    dump(DATA/"causality.json",dict(fixtures=results,variant_checks=checked,nonempty_changed_labels=label_changes,
       mismatches=0,events=dict(counters),views_checked=views_checks,completed_matched_prefixes=aligned_features))
    print(dict(tests=checked,events=counters,aligned=aligned_features),flush=True)
if __name__=="__main__":
    main()
