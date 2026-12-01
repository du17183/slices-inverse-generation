"""Check archived plans and recovered endpoint immutability."""
from collections import Counter,defaultdict
import math

from common60 import HERE, dump, load, seed
from data60 import BOS, EOS, MASK, PAD
from edit60 import replay, choose

coverage=Counter()
checks=Counter()
failed=Counter()
for file in sorted((HERE/"generation/main").glob("block_*.json")):
    fr=load(file)
    for cohort in zip(*(fr[k][0] for k in ("B0","B3","B4","B5","B6")),strict=True):
        initial,*edits=cohort
        assert len({r["request_id"] for r in cohort})==1
        if any(r["fixed_token_ok"] is None for r in edits):
            assert all(r["fixed_token_ok"] is None for r in edits)
            failed[edits[0]["editor_failure"]]+=1
            continue
        coverage["complete_matched_plans"]+=1
        before=[BOS,*initial["token_ids"][:initial["first_eos"]+1]]
        events=replay(before)
        masks=choose(events,seed("main",initial["request_id"],"mask"),.2)
        sizes=set()
        by_event={e[0]:e for e in events if e[1]=="EDGE"}
        edges=list(by_event)
        idx={k:i for i,k in enumerate(edges)}
        degrees=Counter(u for e in by_event.values() for u in set(e[5][:2]))
        def sig(e):
            endpoints=set(by_event[e][5][:2])
            degree=sum(degrees[u] for u in endpoints)/len(endpoints)
            return min(3,4*idx[e]//len(edges)),int(math.log2(degree))
        def connected(events):
            remaining=set(events)
            have={min(remaining)}
            remaining-=have
            while remaining:
                added={k for k in remaining if any(set(by_event[k][5][:2]) & set(by_event[h][5][:2]) for h in have)}
                if not added:
                    return False
                remaining-=added
                have|=added
            return True
        for row in edits:
            k=row["arm"]
            found=masks[k]
            assert row["policy_mask_slots"]==list(found.slots) and row["policy_mask_events"]==list(found.event_ids)
            sizes.add(len(found.slots))
            after=[BOS,*row["token_ids"][:len(before)-1]]
            assert not (PAD in after or MASK in after)
            assert len(before)==len(after) and before[-1]==after[-1]==EOS
            frozen=set(found.slots)
            assert all(a==b or j in frozen for j,(a,b) in enumerate(zip(before,after,strict=True)))
            checks[k]+=1
        assert len(sizes)==1
        a,b=masks["B5"].event_ids,masks["B6"].event_ids
        assert connected(a) and a!=b and Counter(map(sig,a))==Counter(map(sig,b))
        coverage["B5_masks_at_least_two_edges"]+=len(a)>=2
        coverage["B6_connected_at_least_two_edges"]+=len(b)>=2 and connected(b)
        coverage["B4_connected_at_least_two_edges"]+=len(a)>=2 and connected(masks["B4"].event_ids)
dump("metrics/paired_mask_audit.json",dict(coverage=coverage,immutable_checked=checks,
           ineligible_reasons=failed,number_of_requests=coverage["complete_matched_plans"]+sum(failed.values())))
