"""Audit parent, committed prefix and structural repeat identities from saved rounds."""
from pathlib import Path
from collections import defaultdict,Counter
from io34 import HERE,DATA,read,dump,csv_out

def main():
    result=[]
    for p in sorted((HERE/"runs/map").glob("*/Q[45]/rounds.json")):
        known={}
        archive=None
        event={x["sample_id"]:x["reason"] for x in read(p.parent/"archive.json")["events"]}
        for b in read(p):
            if b["selection"]:
                assert len(b["selection"])==len(b["requests"])
                for a,r in zip(b["selection"],b["requests"],strict=True):
                    t=r["prefix_input"]
                    assert r["token_ids"][:len(t)]==t
                    parent=known.get(a["parent"])
                    assert bool(parent)==(not a["fallback"])
                    if parent:
                        assert a["parent"] in archive and t==parent["token_ids"][:len(t)]
                    same=bool(parent and r.get("composition") and parent.get("composition")==r.get("composition"))
                    result.append(dict(child=r["sample_id"],parent=a["parent"],method=p.parent.name,pool=p.parent.parent.name,
                        fraction=a["fraction"],prefix_tokens=len(t),fallback=a["fallback"],reasonable=r["reasonable"],
                        same_composition=same,event=event[r["sample_id"]]))
            known.update({r["sample_id"]:r for r in b["requests"]})
            archive=set(b["archive_items"])
    assert len(result)==2*3*32
    csv_out(DATA/"mutation_parent_links.csv",result)
    count={}
    for arm in ("Q4","Q5"):
        t=[x for x in result if x["method"]==arm]
        count[arm]=dict(requests=len(t),matched_prefix=len([x for x in t if not x["fallback"]]),
            reasonable=sum(x["reasonable"] for x in t),same_composition=sum(x["same_composition"] and x["reasonable"] for x in t),
            outcomes=dict(Counter(x["event"] for x in t)))
    dump(DATA/"mutation_readback.json",count)
    print(count)

if __name__=="__main__":
    main()
