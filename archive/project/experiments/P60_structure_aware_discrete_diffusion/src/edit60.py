"""Fixed slots and event selection using the frozen P43/P30 grammar."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random

from data60 import BOS, EOS, G, MASK, PAD, VOCAB, read_events
from mask30 import Masks, Prefix

BANNED=(BOS,EOS,PAD)


@dataclass(frozen=True)
class EditMask:
    slots: tuple
    event_ids: tuple


def replay(ids):
    """Parse and replay completed text from the raw BOS, never feed a hole."""
    if any(i in (PAD,MASK) for i in ids):
        raise ValueError("Unexpected padding or unresolved MASK")
    events=read_events(list(ids))
    ctrl=Masks(G)
    state=Prefix(G)
    for j,w in enumerate(ids[1:]):
        if w not in ctrl.allowed_ids(state,415-j):
            raise ValueError(f"Frozen C2 veto at {j+1}")
        state.append(VOCAB[w])
    if state.phase!="ended":
        raise ValueError("No legal EOS")
    return events


def choose(events,key,ratio=.20):
    edges=[e for e in events if e[1]=="EDGE"]
    if not edges or any(e[3]-e[2]!=3 for e in edges):
        raise ValueError("Unsupported or absent fixed-width edge events")
    k=max(1,math.ceil(ratio*len(edges)))
    # Exact coverage is recorded for each initial structure. Lack of a connected
    # selection or matched control is a paired eligibility failure, not a redraw.
    rng=random.Random(key)
    endpoints=[frozenset(e[5][:2]) for e in edges]
    by_node=defaultdict(set)
    degree=Counter()
    for j,nodes in enumerate(endpoints):
        for u in nodes:
            by_node[u].add(j)
            degree[u]+=1
    unused=set(range(len(edges)))
    components=[]
    while unused:
        start=min(unused)
        stack=[start]
        component={start}
        while stack:
            u=stack.pop()
            neigh=set.union(*(by_node[n] for n in endpoints[u]))-component
            component.update(neigh)
            stack.extend(sorted(neigh))
        unused.difference_update(component)
        if len(component)>=k:
            components.extend(sorted(component))
    reference=rng.sample(range(len(edges)),k)
    token_pool=[i for e in edges for i in range(e[2],e[3])]
    masks={"B3":EditMask(tuple(sorted(rng.sample(token_pool,3*k))),())}

    def as_mask(items):
        return EditMask(tuple(sorted(i for j in items for i in range(edges[j][2],edges[j][3]))),
                        tuple(sorted(edges[i][0] for i in items)))

    masks["B4"]=as_mask(reference)
    if not components:
        return masks
    connected={rng.choice(components)}
    for _ in range(k-1):
        candidates=set.union(*(by_node[n] for j in connected for n in endpoints[j]))-connected
        connected.add(rng.choice(sorted(candidates)))
    masks["B5"]=as_mask(connected)
    d=lambda j:sum(degree[u] for u in endpoints[j])/len(endpoints[j])
    strata=defaultdict(list)
    def section(j):
        return min(3,4*j//len(edges)),int(math.log2(d(j)))
    for j in range(len(edges)):
        strata[section(j)].append(j)
    demands=Counter(map(section,connected))
    # Each stratum has at least the source assignments. Exclude exact match
    # with B5 without selecting on the resulting graph or property.
    for _ in range(16):
        matched={j for cell,n in sorted(demands.items()) for j in rng.sample(strata[cell],n)}
        if matched!=connected:
            masks["B6"]=as_mask(matched)
            break
    return masks


def inspect_edit(original,candidate,mask):
    positions=frozenset(mask.slots)
    if len(original)!=len(candidate) or any(a!=b and j not in positions for j,(a,b) in enumerate(zip(original,candidate))):
        raise ValueError("Immutable token changed")
    before=replay(original)
    after=replay(candidate)
    if [(x[1],x[2],x[3]) for x in before]!=[(x[1],x[2],x[3]) for x in after]:
        raise ValueError("Fixed-length event slots changed")
    return after
