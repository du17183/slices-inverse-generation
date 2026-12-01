"""Certified whole-edge permutations in the original periodic basis."""
from collections import Counter, deque
import hashlib
import random

from event43 import BOS, EOS, G, read_events, serialized
from mask30 import Prefix, Masks
from common62 import sid


def dependencies(events):
    incident = {}
    for i,event in enumerate(events):
        for node in set(event[5][:2]):
            incident.setdefault(node, []).append(i)
    neighbors = [set() for _ in events]
    for edges in incident.values():
        for i in edges:
            neighbors[i].update(x for x in edges if x != i)
    return neighbors, incident


def traverse(links, events, strategy):
    key = lambda k: (tuple(events[k][4]),k)
    order = []
    seen = set()
    for root in sorted(range(len(links)),key=key):
        if root in seen:
            continue
        stack = deque([root])
        while stack:
            v = stack.popleft() if strategy == 'BFS' else stack.pop()
            if v in seen:
                continue
            order.append(v)
            seen.add(v)
            stack.extend(sorted(links[v]-seen,key=key,reverse=strategy=='DFS'))
    assert sorted(order) == list(range(len(links)))
    return order


def objective(order, links):
    pos = {v:i for i,v in enumerate(order)}
    gaps = [abs(pos[i]-pos[v]) for i in range(len(links)) for v in links[i] if i<v]
    return sum(gaps), gaps


def optimize(start, links, passes=8):
    order = list(start)
    pos = {v:i for i,v in enumerate(order)}
    moved = 0
    count = 0
    for j in range(passes):
        accepted = 0
        positions = range(len(order)-1)
        if j % 2:
            positions = reversed(positions)
        for i in positions:
            a,b = order[i:i+2]
            count += 1
            da = sum(abs(i+1-pos[v])-abs(i-pos[v]) for v in links[a] if v!=b)
            db = sum(abs(i-pos[v])-abs(i+1-pos[v]) for v in links[b] if v!=a)
            if da+db < 0:
                order[i:i+2] = b,a
                pos.update({b:i,a:i+1})
                moved += 1
                accepted += 1
        if accepted == 0:
            break
    assert objective(order,links)[0] <= objective(start,links)[0]
    return order,moved,count


def certificate(raw, parsed=None):
    events = read_events(raw, audit=False) if parsed is None else parsed
    assert raw == serialized(events)
    fixed = tuple((e[1],tuple(e[4])) for e in events if e[1]!='EDGE')
    edges = Counter(tuple(e[4]) for e in events if e[1]=='EDGE')
    return fixed,edges


def digest_orbit(cert):
    fixed,edges = cert
    payload = repr((fixed,sorted(edges.items()))).encode()
    return hashlib.sha256(payload).hexdigest()


def c2_replay(raw):
    m = Masks(G)
    st = Prefix(G)
    for i,token in enumerate(raw[1:]):
        if token not in m.allowed_ids(st,415-i):
            return [i,st.phase,G.itos[token]]
        st.append(G.itos[token])
    assert st.phase=='ended'
    return None


def local_metrics(order, edges, links, incident, declaration):
    cost,gaps = objective(order,links)
    rank = {v:i for i,v in enumerate(order)}
    width_prefix = []
    for idx in order:
        width_prefix.append(sum(len(edges[j][4]) for j in order[:rank[idx]]))
    x = {idx:width_prefix[i] for i,idx in enumerate(order)}
    token_gaps = [abs(x[i]-x[j]) for i,neighbors in enumerate(links) for j in neighbors if i<j]
    ref = [edges[0][2]+x[i]+col-declaration[edges[i][5][col]] for i in order for col in (0,1)] if edges else []
    node_gaps = []
    for members in incident.values():
        ranks = sorted(rank[m] for m in members)
        node_gaps.extend(b-a for a,b in zip(ranks,ranks[1:]))
    return dict(J=cost/len(gaps) if gaps else None,pairs=len(gaps),max_gap=max(gaps,default=None),
                mean_token_gap=sum(token_gaps)/len(token_gaps) if token_gaps else None,
                mean_node_event_gap=sum(node_gaps)/len(node_gaps) if node_gaps else None,
                mean_node_reference=sum(ref)/len(ref) if ref else None,
                max_node_reference=max(ref, default=None))


def build(row):
    ids = row['ids']
    events = read_events(ids)
    cert = certificate(ids,events)
    edges = [e for e in events if e[1]=='EDGE']
    first = edges[0][2]
    decl = {e[5][0]:e[2] for e in events if e[1]=='NODE'}
    assert len(ids)==first+sum(len(e[4]) for e in edges)+1
    links,inc = dependencies(edges)
    original = list(range(len(edges)))
    order = {'A0':original, 'BFS':traverse(links,edges,'BFS'), 'DFS':traverse(links,edges,'DFS')}
    rng = random.Random(sid('edge permutation',row['group']))
    random_order=list(original)
    for _ in range(12):
        rng.shuffle(random_order)
        if [edges[i][4] for i in random_order]!=[e[4] for e in edges]:
            break
    order['A1']=random_order
    candidates={}
    for name,value in dict(order).items():
        if name in ('BFS','DFS'):
            order[name+'_TLS'],moved,searched=optimize(value,links)
            candidates[name]=dict(swaps=moved,proposals=searched)
    views={}
    for label,q in order.items():
        alt = [*ids[:first],*(x for i in q for x in edges[i][4]),EOS]
        assert certificate(alt)==cert
        assert len(alt)==len(ids) and alt.index(EOS)==ids.index(EOS)
        views[label] = dict(ids=alt,order=q,locality=local_metrics(q,edges,links,inc,decl),c2=c2_replay(alt))
    return dict(group=row['group'],energy=row['energy'],system=row['system'],orbit=digest_orbit(cert),
                views=views,search=candidates,multi=views['A0']['ids']!=views['A1']['ids'])
